

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from torch.utils.tensorboard import SummaryWriter
import json
import os
import gc
from tqdm import tqdm
from typing import Dict, List
from datetime import datetime


def setup_environment():
    """Setup CUDA environment and optimizations"""
    if torch.cuda.is_available():
        available_gpus = torch.cuda.device_count()
        print(f"Detected {available_gpus} GPUs")
        
        if available_gpus >= 2:
            print("Multi-GPU setup available for model parallelism")
        else:
            print("Only 1 GPU available - will use single GPU mode")
    else:
        print("No CUDA available - falling back to CPU")
    
    # Memory optimizations
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:512'
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.8)
        torch.cuda.empty_cache()
        
        # Print GPU info
        for i in range(torch.cuda.device_count()):
            total_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"GPU {i}: {torch.cuda.get_device_name(i)} - {total_memory:.2f}GB")
    
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def cosine_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute cosine loss between two tensors"""
    eps = 1e-8
    
    a_norm = torch.norm(a, dim=-1, keepdim=True)
    b_norm = torch.norm(b, dim=-1, keepdim=True)
    
    a_normalized = a / (a_norm + eps)
    b_normalized = b / (b_norm + eps)
    
    cosine_sim = (a_normalized * b_normalized).sum(dim=-1)
    cosine_sim = torch.clamp(cosine_sim, -1.0 + eps, 1.0 - eps)
    
    loss = 1 - cosine_sim.mean()
    
    if torch.isnan(loss):
        loss = torch.tensor(1.0, device=a.device, requires_grad=True)
    
    return loss


def pool_embeddings(embeddings: torch.Tensor, attention_mask: torch.Tensor, 
                   strategy: str = "eos") -> torch.Tensor:
    """Pool embeddings using different strategies"""
    batch_size, seq_len, hidden_dim = embeddings.shape
    
    if strategy == "eos":
        # EOS token pooling - extract embedding at last valid token position
        pooled = []
        
        for i in range(batch_size):
            seq_mask = attention_mask[i]
            valid_positions = torch.where(seq_mask == 1)[0]
            
            if len(valid_positions) > 0:
                last_pos = valid_positions[-1].item()
                eos_embed = embeddings[i, last_pos]
            else:
                eos_embed = embeddings[i, 0]
                
            pooled.append(eos_embed)
        
        pooled = torch.stack(pooled, dim=0)
        
    elif strategy == "mean":
        # Mean pooling with attention mask
        mask = attention_mask.unsqueeze(-1).float()
        masked_embed = embeddings * mask
        sum_mask = mask.sum(dim=1).clamp(min=1e-5)
        pooled = masked_embed.sum(dim=1) / sum_mask
        
    else:
        raise ValueError(f"Unknown pooling strategy: {strategy}")
    
    return pooled


def setup_tokenizers(model_name: str, custom_token: str):
    """Initialize and configure tokenizers"""
    print("Setting up tokenizers...")
    
    # Load train tokenizer with custom token
    train_tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    train_tokenizer.add_special_tokens({
        'additional_special_tokens': [custom_token]
    })
    
    # Load eval tokenizer (without custom token)
    eval_tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    
    # Verify token addition
    token_id = train_tokenizer.convert_tokens_to_ids(custom_token)
    print(f"Custom token '{custom_token}' has ID: {token_id}")
    print(f"Train tokenizer vocab size: {len(train_tokenizer)}")
    print(f"Eval tokenizer vocab size: {len(eval_tokenizer)}")
    
    return train_tokenizer, eval_tokenizer


def extend_vocabulary(model, train_tokenizer):
    """Extend model vocabulary to accommodate custom token"""
    # Find embedding layer
    embedding_layer = None
    for name, module in model.named_modules():
        if hasattr(module, 'weight') and 'embed' in name.lower():
            embedding_layer = module
            break
            
    if embedding_layer is None:
        raise ValueError("Could not find embedding layer in model")
        
    original_vocab_size = embedding_layer.weight.shape[0]
    new_vocab_size = len(train_tokenizer)
    
    if new_vocab_size > original_vocab_size:
        print(f"Extending vocabulary from {original_vocab_size} to {new_vocab_size}")
        
        # Create new embedding layer
        device = embedding_layer.weight.device
        new_embeddings = torch.nn.Embedding(
            new_vocab_size,
            embedding_layer.weight.shape[1],
            padding_idx=getattr(embedding_layer.weight, 'padding_idx', None)
        ).to(device)
        
        # Copy original embeddings
        new_embeddings.weight.data[:original_vocab_size] = embedding_layer.weight.data
        
        # Initialize new token embeddings
        new_token_embeddings = torch.randn(
            new_vocab_size - original_vocab_size,
            embedding_layer.weight.shape[1],
            device=device
        )
        std = torch.sqrt(torch.tensor(3.0 / embedding_layer.weight.shape[1]))
        new_embeddings.weight.data[original_vocab_size:] = new_token_embeddings * std
        
        # Initialize <subtract> token with "minus" embedding if available
        subtract_id = train_tokenizer.convert_tokens_to_ids("<subtract>")
        if "minus" in train_tokenizer.get_vocab():
            minus_id = train_tokenizer.convert_tokens_to_ids("minus")
            with torch.no_grad():
                new_embeddings.weight.data[subtract_id] = new_embeddings.weight.data[minus_id].clone()
            print(f"Initialized <subtract> token with 'minus' embedding")
        
        # Replace embedding layer
        embedding_layer.weight = new_embeddings.weight
        
        # Update model config
        if hasattr(model, 'config'):
            model.config.vocab_size = new_vocab_size
            
        print("Vocabulary extension completed")
    else:
        print("No vocabulary extension needed")


def create_selective_model(base_model):
    """Create selectively fine-tuned model by freezing most layers"""
    print("Setting up selective fine-tuning...")
    
    # Freeze all parameters
    for param in base_model.parameters():
        param.requires_grad = False
    
    # Unfreeze specific layers
    unfrozen_layers = []
    
    # Strategy 1: Find embedding layer
    embedding_found = False
    for name, module in base_model.named_modules():
        if 'embed' in name.lower() and 'position' not in name.lower() and 'token' in name.lower():
            for param in module.parameters():
                param.requires_grad = True
            unfrozen_layers.append(name)
            embedding_found = True
            print(f"Unfrozen embedding layer: {name}")
            break
    
    # Strategy 2: Find the last transformer layer
    transformer_layer_found = False
    
    # Try to find layers with the highest parameter count
    layer_params = []
    for name, module in base_model.named_modules():
        if hasattr(module, 'weight') and 'embed' not in name.lower():
            param_count = sum(p.numel() for p in module.parameters())
            layer_params.append((name, param_count))
    
    if layer_params:
        # Sort by parameter count and take the largest
        largest_layer = max(layer_params, key=lambda x: x[1])
        
        if largest_layer[1] < 100_000_000:  # Less than 100M params
            for name, module in base_model.named_modules():
                if name == largest_layer[0]:
                    for param in module.parameters():
                        param.requires_grad = True
                    unfrozen_layers.append(name)
                    transformer_layer_found = True
                    print(f"Unfrozen transformer layer: {name}")
                    break
    
    # Strategy 3: Try specific naming patterns
    if not transformer_layer_found:
        for name, module in base_model.named_modules():
            if any(pattern in name for pattern in [
                'layers.23', 'layer.23', 'transformer.23', 'encoder.23',
                'layers.31', 'layer.31', 'transformer.31', 'encoder.31',
                'layers.47', 'layer.47', 'transformer.47', 'encoder.47'
            ]):
                for param in module.parameters():
                    param.requires_grad = True
                unfrozen_layers.append(name)
                transformer_layer_found = True
                print(f"Unfrozen layer by pattern: {name}")
                break
    
    # Print statistics
    total_params = sum(p.numel() for p in base_model.parameters())
    trainable_params = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
    
    print(f"Selective fine-tuning setup:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Training {trainable_params/total_params*100:.2f}% of parameters")
    print(f"   Unfrozen layers: {unfrozen_layers}")
    
    return base_model


def setup_model_parallel_model(model_name: str, train_tokenizer):
    """Setup training model with model parallelism"""
    print("Setting up model parallelism...")
    
    num_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {num_gpus}")
    
    try:
        if num_gpus >= 2:
            print("Attempting model parallelism across multiple GPUs...")
            
            # Use balanced device mapping for model parallelism
            base_model = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                device_map="balanced"  # Let accelerate handle the mapping
            )
            print("Model parallel setup successful with balanced mapping")
            
        else:
            print("Using single GPU setup...")
            base_model = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                device_map={"": 0}
            )
            
    except Exception as e:
        print(f"Model parallel failed: {e}")
        print("Falling back to single GPU...")
        
        base_model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map=None
        )
        base_model = base_model.to("cuda:0")
    
    # Extend vocabulary and apply selective fine-tuning
    extend_vocabulary(base_model, train_tokenizer)
    train_model = create_selective_model(base_model)
    
    # Enable gradient checkpointing if supported
    if hasattr(train_model, 'gradient_checkpointing_enable'):
        try:
            train_model.gradient_checkpointing_enable()
            print("Gradient checkpointing enabled")
        except ValueError:
            print("Model does not support gradient checkpointing")
    
    train_model.train()
    
    # Print model statistics
    total_params = sum(p.numel() for p in train_model.parameters())
    trainable_params = sum(p.numel() for p in train_model.parameters() if p.requires_grad)
    print(f"Model Statistics:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Training {trainable_params/total_params*100:.2f}% of parameters")
    
    return train_model


def setup_data_parallel_model(model_name: str, train_tokenizer):
    """Setup training model with DataParallel"""
    print("Setting up DataParallel...")
    
    try:
        # Load model on single GPU first
        base_model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map=None
        )
        
        base_model = base_model.to("cuda:0")
        print("Model loaded successfully on GPU 0")
        
    except Exception as e:
        print(f"DataParallel setup failed: {e}")
        return setup_model_parallel_model(model_name, train_tokenizer)
    
    # Extend vocabulary and apply selective fine-tuning
    extend_vocabulary(base_model, train_tokenizer)
    train_model = create_selective_model(base_model)
    
    # Wrap with DataParallel
    if torch.cuda.device_count() > 1:
        print(f"Using DataParallel with {torch.cuda.device_count()} GPUs")
        train_model = torch.nn.DataParallel(train_model)
    
    train_model.train()
    return train_model


def setup_train_model(model_name: str, train_tokenizer, strategy="model_parallel"):
    """Setup training model with specified strategy"""
    num_gpus = torch.cuda.device_count()
    
    print(f"Training strategy: {strategy}")
    print(f"Available GPUs: {num_gpus}")
    
    if strategy == "model_parallel":
        return setup_model_parallel_model(model_name, train_tokenizer)
    elif strategy == "data_parallel":
        return setup_data_parallel_model(model_name, train_tokenizer)
    elif strategy == "single_gpu":
        return setup_model_parallel_model(model_name, train_tokenizer)  # Use same setup
    else:
        raise ValueError(f"Unknown training strategy: {strategy}")


class QueryRefineDataset(Dataset):
    """Dataset for query refinement task"""
    
    def __init__(self, path: str, train_tokenizer, eval_tokenizer, custom_token: str, 
                 max_len: int = 128, precomputed_embeddings=None):
        self.data = self._load_data(path)
        self.train_tokenizer = train_tokenizer
        self.eval_tokenizer = eval_tokenizer
        self.custom_token = custom_token
        self.max_len = max_len
        self.precomputed_embeddings = precomputed_embeddings
        
    def _load_data(self, path: str) -> List[Dict]:
        """Load and validate dataset"""
        data = []
        with open(path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"Warning: Skipping invalid JSON at line {line_num}: {e}")
                        continue
        data = data[:50]  # Limit for demo
        print(f"Loaded {len(data)} valid examples from dataset")
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        ex = self.data[idx]
        
        # Setup tokenizers
        if self.train_tokenizer.pad_token is None:
            self.train_tokenizer.pad_token = self.train_tokenizer.eos_token
            self.train_tokenizer.pad_token_id = self.train_tokenizer.eos_token_id
        if self.eval_tokenizer.pad_token is None:
            self.eval_tokenizer.pad_token = self.eval_tokenizer.eos_token
            self.eval_tokenizer.pad_token_id = self.eval_tokenizer.eos_token_id
            
        self.train_tokenizer.padding_side = "right"
        self.eval_tokenizer.padding_side = "right"
        
        # Compose input text
        x_text = f"{ex['orig_query']} {self.custom_token} {ex['retrieved_info']}"
        
        # Tokenize X input
        x_tok = self.train_tokenizer(
            x_text + self.train_tokenizer.eos_token,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
            add_special_tokens=False
        )
        
        if self.precomputed_embeddings is not None:
            return {
                "x_input_ids": x_tok["input_ids"][0],
                "x_attention_mask": x_tok["attention_mask"][0],
                "y_embedding": self.precomputed_embeddings[idx],
            }
        else:
            # Tokenize Y text
            y_text = ex['rephrased_query']
            y_tok = self.eval_tokenizer(
                y_text + self.eval_tokenizer.eos_token,
                padding="max_length",
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
                add_special_tokens=False
            )
            
            return {
                "x_input_ids": x_tok["input_ids"][0],
                "x_attention_mask": x_tok["attention_mask"][0],
                "y_input_ids": y_tok["input_ids"][0],
                "y_attention_mask": y_tok["attention_mask"][0],
            }


def setup_eval_model(model_name: str):
    """Setup evaluation model on single GPU"""
    print("Setting up evaluation model...")
    
    eval_model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map={"": 0}
    )
    eval_model.eval()
    for param in eval_model.parameters():
        param.requires_grad = False
    
    print(f"Eval model loaded on GPU 0")
    return eval_model


def precompute_embeddings(dataset, eval_model, device, batch_size=1, pooling_strategy="eos"):
    """Precompute all ground truth embeddings"""
    print("Precomputing ground truth embeddings...")
    
    precompute_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_embeddings = []
    eval_model.eval()
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(precompute_loader, desc="Precomputing")):
            y_ids = batch["y_input_ids"].to(device)
            y_mask = batch["y_attention_mask"].to(device)
            
            y_out = eval_model(input_ids=y_ids, attention_mask=y_mask)
            
            y_embeds = pool_embeddings(
                embeddings=y_out["sentence_embeddings"],
                attention_mask=y_mask,
                strategy=pooling_strategy
            )
            
            all_embeddings.append(y_embeds.cpu())
            
            # Cleanup
            del y_out, y_embeds, y_ids, y_mask, batch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    all_embeddings = torch.cat(all_embeddings, dim=0)
    print(f"Precomputed {len(all_embeddings)} embeddings")
    
    return all_embeddings


def load_dataset(dataset_path, train_tokenizer, eval_tokenizer, eval_model=None, device=None, 
                max_length=48, pooling_strategy="eos"):
    """Load and prepare dataset with optional precomputed embeddings"""
    print("Loading dataset...")
    
    # Load original dataset
    original_dataset = QueryRefineDataset(
        dataset_path,
        train_tokenizer,
        eval_tokenizer,
        "<subtract>",
        max_length
    )
    
    # Split dataset
    train_size = int(0.9 * len(original_dataset))
    val_size = len(original_dataset) - train_size
    train_indices, val_indices = torch.utils.data.random_split(
        range(len(original_dataset)), [train_size, val_size]
    )
    
    # Precompute embeddings if eval_model is provided
    if eval_model is not None and device is not None:
        print("Precomputing embeddings...")
        all_embeddings = precompute_embeddings(original_dataset, eval_model, device, batch_size=1, pooling_strategy=pooling_strategy)
        
        # Split embeddings
        train_embeddings = all_embeddings[train_indices.indices]
        val_embeddings = all_embeddings[val_indices.indices]
        
        # Create datasets with precomputed embeddings
        train_dataset = QueryRefineDataset(
            dataset_path,
            train_tokenizer,
            eval_tokenizer,
            "<subtract>",
            max_length,
            precomputed_embeddings=train_embeddings
        )
        val_dataset = QueryRefineDataset(
            dataset_path,
            train_tokenizer,
            eval_tokenizer,
            "<subtract>",
            max_length,
            precomputed_embeddings=val_embeddings
        )
        
        # Use only the data that corresponds to our split
        train_dataset.data = [original_dataset.data[i] for i in train_indices.indices]
        val_dataset.data = [original_dataset.data[i] for i in val_indices.indices]
        
    else:
        # Use original approach without precomputation
        train_dataset = torch.utils.data.Subset(original_dataset, train_indices.indices)
        val_dataset = torch.utils.data.Subset(original_dataset, val_indices.indices)
    
    # Create data loaders
    batch_size = 1
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    return train_loader, val_loader


def setup_optimizer_and_scheduler(train_model, train_loader, learning_rate=5e-6, num_epochs=10):
    """Setup optimizer and learning rate scheduler"""
    optimizer = torch.optim.AdamW(
        train_model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
        eps=1e-8,
        betas=(0.9, 0.999)
    )
    
    # Calculate accumulation steps
    effective_batch_size = 2
    batch_size = 1
    accumulation_steps = effective_batch_size // batch_size
    total_steps = len(train_loader) * num_epochs // accumulation_steps
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )
    
    print(f"Gradient accumulation steps: {accumulation_steps}")
    print(f"Effective batch size: {effective_batch_size}")
    
    return optimizer, scheduler, accumulation_steps


def validate(model, val_loader, device, pooling_strategy="eos"):
    """Validate model performance"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    # Detect if we're using DataParallel
    is_data_parallel = isinstance(model, torch.nn.DataParallel)
    
    if is_data_parallel:
        input_device = device
    else:
        # For model parallelism, find the device of the first layer
        first_layer_device = None
        for name, param in model.named_parameters():
            if param.requires_grad:
                first_layer_device = param.device
                break
        
        if first_layer_device is None:
            first_layer_device = device
        
        input_device = first_layer_device
    
    with torch.no_grad():
        for batch in val_loader:
            x_ids = batch["x_input_ids"].to(input_device)
            x_mask = batch["x_attention_mask"].to(input_device)
            
            if is_data_parallel:
                y_embed = batch["y_embedding"].to(input_device)
            else:
                y_embed = batch["y_embedding"]
            
            # Forward pass
            x_out = model(input_ids=x_ids, attention_mask=x_mask)
            x_embed = x_out["sentence_embeddings"]
            
            if not is_data_parallel:
                output_device = x_embed.device
                y_embed = y_embed.to(output_device)
            
            # Process embeddings
            x_embed = pool_embeddings(
                embeddings=x_embed,
                attention_mask=x_mask,
                strategy=pooling_strategy
            )
            x_embed = x_embed.squeeze(0) if x_embed.dim() > 1 else x_embed
            
            loss = cosine_loss(x_embed, y_embed)
            total_loss += loss.item()
            num_batches += 1
            
            # Cleanup
            del x_embed, y_embed, loss, x_out
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    model.train()
    return total_loss / num_batches


def train_epoch(train_model, train_loader, optimizer, scheduler, device, pooling_strategy="eos", 
                epoch=1, writer=None, accumulation_steps=2):
    """Train for one epoch"""
    train_model.train()
    
    # Detect device placement
    is_data_parallel = isinstance(train_model, torch.nn.DataParallel)
    
    if is_data_parallel:
        input_device = device
    else:
        first_layer_device = None
        for name, param in train_model.named_parameters():
            if param.requires_grad:
                first_layer_device = param.device
                break
        
        if first_layer_device is None:
            first_layer_device = device
        
        input_device = first_layer_device
    
    train_loss = 0
    train_pbar = tqdm(train_loader, desc=f"Training Epoch {epoch}")
    
    for batch_idx, batch in enumerate(train_pbar):
        x_ids = batch["x_input_ids"].to(input_device)
        x_mask = batch["x_attention_mask"].to(input_device)
        
        if is_data_parallel:
            y_embed = batch["y_embedding"].to(input_device)
        else:
            y_embed = batch["y_embedding"]
        
        # Forward pass
        x_out = train_model(input_ids=x_ids, attention_mask=x_mask)
        x_embed = x_out["sentence_embeddings"]
        
        if not is_data_parallel:
            output_device = x_embed.device
            y_embed = y_embed.to(output_device)
        
        # Process embeddings
        x_embed = pool_embeddings(
            embeddings=x_embed,
            attention_mask=x_mask,
            strategy=pooling_strategy
        )
        x_embed = x_embed.squeeze(0) if x_embed.dim() > 1 else x_embed
        
        # Convert to float32 for stability
        x_embed = x_embed.float()
        y_embed = y_embed.float()
        
        # Loss
        loss = cosine_loss(x_embed, y_embed)
        
        # Accumulate
        loss = loss / accumulation_steps
        train_loss += loss.item() * accumulation_steps
        loss.backward()
        
        if (batch_idx + 1) % accumulation_steps == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            
        train_pbar.set_postfix({
            'loss': f'{loss.item() * accumulation_steps:.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.2e}'
        })
        
        # Tensorboard
        if writer is not None and (batch_idx + 1) % accumulation_steps == 0:
            global_step = (epoch - 1) * len(train_loader) + batch_idx
            writer.add_scalar('Loss/Train', loss.item() * accumulation_steps, global_step)
            writer.add_scalar('Learning_Rate', scheduler.get_last_lr()[0], global_step)
        
        # Cleanup
        del x_embed, y_embed, loss, x_out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return train_loss / len(train_loader)


def save_checkpoint(model, optimizer, epoch, val_loss, train_loss, checkpoint_dir="checkpoints", is_best=False):
    """Save model checkpoint"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    if is_best:
        model.save_pretrained(f'{checkpoint_dir}/best_model')
        torch.save({
            'epoch': epoch,
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'train_loss': train_loss,
        }, f'{checkpoint_dir}/best_model_info.pt')
        print(f"New best model saved! Val Loss: {val_loss:.4f}")
    else:
        model.save_pretrained(f'{checkpoint_dir}/epoch_{epoch+1}')
        torch.save({
            'epoch': epoch,
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'train_loss': train_loss,
        }, f'{checkpoint_dir}/epoch_{epoch+1}_info.pt')


def train_demo(model_name="nvidia/NV-Embed-v2", dataset_path="dataset.jsonl", 
               strategy="model_parallel", num_epochs=10, learning_rate=5e-6,
               max_length=48, pooling_strategy="eos"):
    """Demo training function"""
    print("Multi-GPU Fine-tuning Demo for NV-Embed-v2")
    print("="*60)
    
    # Setup environment
    gpu_count = setup_environment()
    
    # Configure strategy based on available GPUs
    print(f"\nGPU Configuration:")
    if gpu_count >= 2:
        print("Multi-GPU setup detected - using model parallelism")
        strategy = "model_parallel"
    elif gpu_count == 1:
        print("Single GPU detected - using single GPU mode")
        strategy = "single_gpu"
    else:
        print("No GPU detected - using CPU mode")
        strategy = "single_gpu"
    
    # Setup tokenizers
    train_tokenizer, eval_tokenizer = setup_tokenizers(model_name, "<subtract>")
    
    # Get device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Step 1: Setup eval model and precompute embeddings
    print("\nStep 1: Precomputing embeddings")
    eval_model = setup_eval_model(model_name)
    
    # Load dataset with precomputed embeddings
    train_loader, val_loader = load_dataset(
        dataset_path, train_tokenizer, eval_tokenizer, eval_model, device,
        max_length=max_length, pooling_strategy=pooling_strategy
    )
    
    # Step 2: Clear eval model and setup training model
    print("\nStep 2: Setting up training model")
    del eval_model  # Free GPU memory
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    # Setup training model
    train_model = setup_train_model(model_name, train_tokenizer, strategy)
    
    # Setup optimizer and scheduler
    optimizer, scheduler, accumulation_steps = setup_optimizer_and_scheduler(
        train_model, train_loader, learning_rate, num_epochs
    )
    
    # Step 3: Start training
    print("\nStep 3: Starting training")
    print(f"Strategy: {strategy}")
    print(f"Batch size: 1")
    print(f"Effective batch size: 2")
    print(f"Accumulation steps: {accumulation_steps}")
    
    # Create output directories
    checkpoint_dir = "checkpoints"
    log_dir = "logs"
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # Setup tensorboard
    writer = SummaryWriter(f'{log_dir}/fine_tuning')
    
    best_val_loss = float('inf')
    
    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        
        # Training
        avg_train_loss = train_epoch(
            train_model, train_loader, optimizer, scheduler,
            device, pooling_strategy, epoch, writer, accumulation_steps
        )
        
        # Validation
        val_loss = validate(train_model, val_loader, device, pooling_strategy)
        
        print(f"Epoch {epoch} - Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Log validation metrics
        writer.add_scalar('Loss/Validation', val_loss, epoch)
        writer.add_scalar('Loss/Train_Avg', avg_train_loss, epoch)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(train_model, optimizer, epoch, val_loss, avg_train_loss, checkpoint_dir, is_best=True)
        
        # Save checkpoint periodically
        if epoch % 5 == 0:
            save_checkpoint(train_model, optimizer, epoch, val_loss, avg_train_loss, checkpoint_dir, is_best=False)
        
        # Memory cleanup after epoch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    
    writer.close()
    print(f"\nTraining completed! Best validation loss: {best_val_loss:.4f}")
    print(f"Final checkpoints saved in: {checkpoint_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='NV-Embed-v2 Fine-tuning with Model Parallelism')
    parser.add_argument('--epochs', type=int, default=10, help='Total number of training epochs')
    parser.add_argument('--learning-rate', type=float, default=5e-6, help='Learning rate')
    parser.add_argument('--max-length', type=int, default=48, help='Maximum sequence length')
    parser.add_argument('--strategy', type=str, default='model_parallel', 
                       choices=['model_parallel', 'data_parallel', 'single_gpu'], 
                       help='Training strategy')
    parser.add_argument('--pooling-strategy', type=str, default='eos', 
                       choices=['eos', 'mean'], 
                       help='Pooling strategy for embeddings')
    parser.add_argument('--dataset-path', type=str, default='dataset.jsonl', 
                       help='Path to dataset file')
    parser.add_argument('--model-name', type=str, default='nvidia/NV-Embed-v2', 
                       help='Model name or path')
    
    args = parser.parse_args()
    
    train_demo(
        model_name=args.model_name,
        dataset_path=args.dataset_path,
        strategy=args.strategy,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        pooling_strategy=args.pooling_strategy
    )





