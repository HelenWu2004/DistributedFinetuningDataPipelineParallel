import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
import json
from tqdm import tqdm
import os
from torch.utils.tensorboard import SummaryWriter
from peft import LoraConfig, get_peft_model, TaskType
import gc
import argparse
import random
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple
import pickle
import hashlib


@dataclass
class TrainExample:
    """Unified training example with all necessary data"""
    x_token_ids: torch.Tensor
    x_attention_mask: torch.Tensor
    y_embedding: torch.Tensor
    x_text: str
    orig_query_token_ids: torch.Tensor
    orig_query_attention_mask: torch.Tensor
    orig_query_embedding: torch.Tensor
    orig_query_text: str
    
    def to(self, device):
        """Move all tensors to specified device"""
        return TrainExample(
            x_token_ids=self.x_token_ids.to(device),
            x_attention_mask=self.x_attention_mask.to(device),
            y_embedding=self.y_embedding.to(device),
            x_text=self.x_text,
            orig_query_token_ids=self.orig_query_token_ids.to(device),
            orig_query_attention_mask=self.orig_query_attention_mask.to(device),
            orig_query_embedding=self.orig_query_embedding.to(device),
            orig_query_text=self.orig_query_text
        )


def setup_distributed():
    """Setup distributed training"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        print('Not using distributed mode')
        return None, None, None

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl', init_method='env://')
    dist.barrier()
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    return rank, world_size, local_rank


def set_global_seed(seed):
    """Set global seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def eos(hidden, mask, tokenizer=None):
    """EOS pooling - extracts embedding from the last position"""
    return hidden[:, -1, :]


def compute_eval_embedding(text, tokenizer, model, device, max_length=64):
    """Compute evaluation embedding for a single text using EOS pooling"""
    inputs = tokenizer(
        text, 
        return_tensors="pt", 
        padding="max_length", 
        truncation=True, 
        max_length=max_length
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        return eos(outputs.last_hidden_state, attention_mask, tokenizer).squeeze(0).cpu()


def build_batch(example_map: Dict[int, TrainExample], indices: List[int], device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Centralized batch builder"""
    examples = [example_map[i] for i in indices if i in example_map]
    
    if not examples:
        raise ValueError(f"No valid examples found for indices: {indices}")
    
    x_ids = torch.stack([ex.x_token_ids for ex in examples]).to(device, non_blocking=True)
    x_mask = torch.stack([ex.x_attention_mask for ex in examples]).to(device, non_blocking=True)
    y_embed = torch.stack([ex.y_embedding for ex in examples]).to(device, non_blocking=True)
    
    orig_ids = torch.stack([ex.orig_query_token_ids for ex in examples]).to(device, non_blocking=True)
    orig_mask = torch.stack([ex.orig_query_attention_mask for ex in examples]).to(device, non_blocking=True)
    orig_embed = torch.stack([ex.orig_query_embedding for ex in examples]).to(device, non_blocking=True)
    
    return x_ids, x_mask, y_embed, orig_ids, orig_mask, orig_embed


def load_models_and_tokenizers():
    """Load models and tokenizers"""
    print("Loading tokenizers...")
    train_tokenizer = AutoTokenizer.from_pretrained("intfloat/e5-mistral-7b-instruct")
    train_tokenizer.add_special_tokens({'additional_special_tokens': ['<subtract>']})
    eval_tokenizer = AutoTokenizer.from_pretrained("intfloat/e5-mistral-7b-instruct")

    print("Loading base model...")
    base_model = AutoModel.from_pretrained(
        "intfloat/e5-mistral-7b-instruct",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )
    base_model.resize_token_embeddings(len(train_tokenizer))

    lora_config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        inference_mode=False,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )

    print("Applying LoRA...")
    train_model = get_peft_model(base_model, lora_config)
    train_model.print_trainable_parameters()

    print("Loading evaluation model...")
    eval_model = AutoModel.from_pretrained(
        "intfloat/e5-mistral-7b-instruct",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )
    eval_model.eval()
    for p in eval_model.parameters():
        p.requires_grad = False
    
    return train_model, eval_model, train_tokenizer, eval_tokenizer


class QueryRefineDataset(Dataset):
    def __init__(self, path, train_tokenizer, eval_tokenizer, max_len=64):
        self.data = []
        with open(path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        self.data.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"Warning: Skipping invalid JSON at line {line_num}: {e}")
                        continue
        self.train_tokenizer = train_tokenizer
        self.eval_tokenizer = eval_tokenizer
        self.max_len = max_len
        print(f"Loaded {len(self.data)} valid examples from dataset")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ex = self.data[idx]
        x_text = f"{ex['orig_query']} <subtract> {ex['retrieved_info']}"
        y_text = ex['rephrased_query']

        x_tok = self.train_tokenizer(
            x_text, padding="max_length", truncation=True, max_length=self.max_len, return_tensors="pt"
        )
        y_tok = self.eval_tokenizer(
            y_text, padding="max_length", truncation=True, max_length=self.max_len, return_tensors="pt"
        )

        return idx, {
            "x_input_ids": x_tok["input_ids"].squeeze(0),
            "x_attention_mask": x_tok["attention_mask"].squeeze(0),
            "y_input_ids": y_tok["input_ids"].squeeze(0),
            "y_attention_mask": y_tok["attention_mask"].squeeze(0),
            "raw_data": ex,
            "x_text": x_text,
            "y_text": y_text
        }


def generate_cache_key(dataset_path, dataset_size, max_len=64):
    """Generate a cache key based on dataset content and configuration"""
    if os.path.exists(dataset_path):
        stat = os.stat(dataset_path)
        file_mtime = stat.st_mtime
        file_size = stat.st_size
    else:
        file_mtime = 0
        file_size = 0
    
    key_components = f"{dataset_path}_{dataset_size}_{max_len}_{file_mtime}_{file_size}"
    cache_key = hashlib.md5(key_components.encode()).hexdigest()
    return cache_key


def save_precomputed_cache(examples_dict, cache_key, split_name):
    """Save precomputed examples to cache file"""
    cache_dir = "cache"
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"precomputed_{split_name}_{cache_key}.pkl")
    
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(examples_dict, f)
        print(f"Saved {len(examples_dict)} {split_name} examples to cache: {cache_file}")
        return True
    except Exception as e:
        print(f"Failed to save cache: {e}")
        return False


def load_precomputed_cache(cache_key, split_name):
    """Load precomputed examples from cache file"""
    cache_dir = "cache"
    cache_file = os.path.join(cache_dir, f"precomputed_{split_name}_{cache_key}.pkl")
    
    if not os.path.exists(cache_file):
        return None
    
    try:
        with open(cache_file, 'rb') as f:
            examples_dict = pickle.load(f)
        print(f"Loaded {len(examples_dict)} {split_name} examples from cache: {cache_file}")
        return examples_dict
    except Exception as e:
        print(f"Failed to load cache: {e}")
        return None


def precompute_examples(dataset, eval_model, eval_tokenizer, train_tokenizer, device, split_name="train", dataset_path="dataset.jsonl", use_cache=True) -> Dict[int, TrainExample]:
    """Precompute training examples with caching support"""
    
    if use_cache:
        cache_key = generate_cache_key(dataset_path, len(dataset), max_len=64)
        cached_examples = load_precomputed_cache(cache_key, split_name)
        if cached_examples is not None:
            return cached_examples
    
    print(f"Computing {split_name} examples (cache miss or disabled)...")
    eval_model.eval()
    eval_model = eval_model.to(device)
    examples = {}
    
    with torch.no_grad():
        for i in tqdm(range(len(dataset)), desc=f"Precomputing {split_name} examples"):
            dataset_item = dataset[i]
            
            if isinstance(dataset_item, tuple):
                idx, item = dataset_item
            else:
                idx = i
                item = dataset_item
            
            x_token_ids = item["x_input_ids"]
            x_attention_mask = item["x_attention_mask"]
            x_text = item["x_text"]
            
            orig_query_text = item["raw_data"]["orig_query"]
            
            orig_tok = train_tokenizer(
                orig_query_text, 
                padding="max_length", 
                truncation=True, 
                max_length=64,
                return_tensors="pt"
            )
            orig_query_token_ids = orig_tok["input_ids"].squeeze(0).cpu()
            orig_query_attention_mask = orig_tok["attention_mask"].squeeze(0).cpu()
            
            orig_query_embedding = compute_eval_embedding(
                orig_query_text, 
                eval_tokenizer, 
                eval_model, 
                device
            )
            
            y_embedding = compute_eval_embedding(
                item["raw_data"]["rephrased_query"], 
                eval_tokenizer, 
                eval_model, 
                device
            )
            
            examples[idx] = TrainExample(
                x_token_ids=x_token_ids.cpu(),
                x_attention_mask=x_attention_mask.cpu(),
                y_embedding=y_embedding,
                x_text=x_text,
                orig_query_token_ids=orig_query_token_ids,
                orig_query_attention_mask=orig_query_attention_mask,
                orig_query_embedding=orig_query_embedding,
                orig_query_text=orig_query_text
            )
    
    print(f"Precomputed {len(examples)} {split_name} examples")
    
    if use_cache:
        save_precomputed_cache(examples, cache_key, split_name)
    
    return examples


def cosine_loss(a, b):
    """Compute cosine loss between two embedding tensors"""
    a_norms = torch.norm(a, dim=-1, keepdim=True)
    b_norms = torch.norm(b, dim=-1, keepdim=True)
    
    epsilon = 1e-8
    a_normalized = a / (a_norms + epsilon)
    b_normalized = b / (b_norms + epsilon)
    
    cosine_loss_per_sample = 1 - (a_normalized * b_normalized).sum(dim=-1)
    return cosine_loss_per_sample.sum(), cosine_loss_per_sample.size(0)


def adaptive_weighting_loss(x_embed, y_embed, orig_embed_train, orig_embed_eval, base_alpha=0.7, adaptation_factor=0.1):
    """
    Adaptive weighting based on relative loss magnitudes
    - Automatically adjusts weights based on relative loss magnitudes
    - If main_loss >> consistency_loss, gives more weight to main_loss
    """
    main_loss_sum, batch_size = cosine_loss(x_embed, y_embed)
    consistency_loss_sum, _ = cosine_loss(orig_embed_train, orig_embed_eval)
    
    main_loss_avg = main_loss_sum / batch_size
    consistency_loss_avg = consistency_loss_sum / batch_size
    
    total_loss = main_loss_avg + consistency_loss_avg + 1e-8
    main_ratio = main_loss_avg / total_loss
    consistency_ratio = consistency_loss_avg / total_loss
    
    alpha = base_alpha + adaptation_factor * (main_ratio - 0.5)
    alpha = torch.clamp(torch.tensor(alpha), 0.3, 0.9).item()
    beta = 1 - alpha
    
    total_loss_sum = alpha * main_loss_sum + beta * consistency_loss_sum
    
    return total_loss_sum, batch_size, {
        'main_loss': main_loss_avg.item(),
        'consistency_loss': consistency_loss_avg.item(),
        'alpha': alpha,
        'beta': beta,
        'main_ratio': main_ratio.item(),
        'consistency_ratio': consistency_ratio.item()
    }


def validate_with_examples(model, val_loader, val_examples, device, rank, world_size, tokenizer, epoch=1):
    """Validation function with adaptive weighting"""
    model.eval()
    total_loss_sum = 0
    total_samples_count = 0
    main_loss_total = 0
    consistency_loss_total = 0
    
    with torch.no_grad():
        for batch_data in val_loader:
            subset_indices = batch_data[0].tolist()
            batch = batch_data[1]
            
            x_ids, x_mask, y_embed, orig_ids, orig_mask, orig_embed = build_batch(val_examples, subset_indices, device)
            
            x_out = model(input_ids=x_ids, attention_mask=x_mask)
            x_embed = eos(x_out.last_hidden_state, x_mask, tokenizer)
            
            orig_out = model(input_ids=orig_ids, attention_mask=orig_mask)
            orig_embed_train = eos(orig_out.last_hidden_state, orig_mask, tokenizer)
            
            loss_sum, batch_size, loss_info = adaptive_weighting_loss(x_embed, y_embed, orig_embed_train, orig_embed)
            
            total_loss_sum += loss_sum.item()
            total_samples_count += batch_size
            main_loss_total += loss_info.get('main_loss', 0.0) * batch_size
            consistency_loss_total += loss_info.get('consistency_loss', 0.0) * batch_size
    
    model.train()
    
    if rank is not None:
        total_loss_sum_tensor = torch.tensor(total_loss_sum, device=device)
        total_samples_count_tensor = torch.tensor(total_samples_count, device=device)
        main_loss_total_tensor = torch.tensor(main_loss_total, device=device)
        consistency_loss_total_tensor = torch.tensor(consistency_loss_total, device=device)
        
        dist.all_reduce(total_loss_sum_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_samples_count_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(main_loss_total_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(consistency_loss_total_tensor, op=dist.ReduceOp.SUM)
        
        total_loss_sum = total_loss_sum_tensor.item()
        total_samples_count = total_samples_count_tensor.item()
        main_loss_total = main_loss_total_tensor.item()
        consistency_loss_total = consistency_loss_total_tensor.item()
    
    avg_total_loss = total_loss_sum / total_samples_count
    avg_main_loss = main_loss_total / total_samples_count
    avg_consistency_loss = consistency_loss_total / total_samples_count
    
    return avg_total_loss, avg_main_loss, avg_consistency_loss


def train_demo_adaptive(resume_from_checkpoint=None, total_epochs=10, use_cache=True):
    """Demo training function using adaptive weighting"""
    
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    
    rank, world_size, local_rank = setup_distributed()
    is_distributed = rank is not None
    
    if is_distributed:
        device = torch.device(f'cuda:{local_rank}')
        print(f"Process {rank}/{world_size} using device: {device}")
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Single GPU training on device: {device}")
    
    if not is_distributed or rank == 0:
        print("Using adaptive weighting loss")
    
    train_model, eval_model, train_tokenizer, eval_tokenizer = load_models_and_tokenizers()
    
    train_model = train_model.to(device)
    eval_model = eval_model.to(device)
    
    if is_distributed:
        train_model = DDP(train_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    
    if not is_distributed or rank == 0:
        os.makedirs("checkpoints_demo", exist_ok=True)
        os.makedirs("logs", exist_ok=True)
        writer = SummaryWriter('logs/demo_adaptive')
    else:
        writer = None
    
    set_global_seed(42)
    dataset = QueryRefineDataset("dataset.jsonl", train_tokenizer, eval_tokenizer)
    
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    sdataset_path = "dataset.jsonl"
    if not is_distributed or rank == 0:
        print("Precomputing training examples...")
    train_examples = precompute_examples(train_dataset, eval_model, eval_tokenizer, train_tokenizer, device, "train", dataset_path, use_cache)
    val_examples = precompute_examples(val_dataset, eval_model, eval_tokenizer, train_tokenizer, device, "val", dataset_path, use_cache)
    
    if is_distributed:
        dist.barrier()

    if is_distributed:
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    else:
        train_sampler = None
        val_sampler = None
    
    batch_size_per_gpu = 4 if (world_size is not None and world_size > 1) else 2
    effective_batch_size = batch_size_per_gpu * (world_size if is_distributed else 1)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size_per_gpu, 
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size_per_gpu, 
        sampler=val_sampler,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    if not is_distributed or rank == 0:
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        print(f"Effective batch size: {effective_batch_size}")
    
    optimizer = torch.optim.AdamW(train_model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(train_loader) * total_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=total_steps//10, num_training_steps=total_steps)
    
    start_epoch = 1
    best_val_loss = float('inf')
    
    train_model.train()
    
    for epoch in range(start_epoch, total_epochs + 1):
        if is_distributed:
            train_sampler.set_epoch(epoch)
        
        if not is_distributed or rank == 0:
            print(f"Epoch {epoch}/{total_epochs}")
        
        train_loss_sum = 0
        train_samples_count = 0
        train_main_loss_total = 0
        train_consistency_loss_total = 0
        
        if not is_distributed or rank == 0:
            train_pbar = tqdm(train_loader, desc=f"Training Epoch {epoch}")
        else:
            train_pbar = train_loader
        
        for batch_idx, batch_data in enumerate(train_pbar):
            subset_indices = batch_data[0].tolist()
            batch = batch_data[1]
            
            x_ids, x_mask, y_embed, orig_ids, orig_mask, orig_embed = build_batch(train_examples, subset_indices, device)
            
            x_out = train_model(input_ids=x_ids, attention_mask=x_mask)
            x_embed = eos(x_out.last_hidden_state, x_mask, train_tokenizer)
            
            orig_out = train_model(input_ids=orig_ids, attention_mask=orig_mask)
            orig_embed_train = eos(orig_out.last_hidden_state, orig_mask, train_tokenizer)
            
            loss_sum, batch_size, loss_info = adaptive_weighting_loss(x_embed, y_embed, orig_embed_train, orig_embed)
            
            loss = loss_sum / batch_size
            
            train_loss_sum += loss_sum.item()
            train_samples_count += batch_size
            train_main_loss_total += loss_info.get('main_loss', 0.0) * batch_size
            train_consistency_loss_total += loss_info.get('consistency_loss', 0.0) * batch_size
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            if not is_distributed or rank == 0:
                progress_info = {
                    'loss': f'{loss.item():.4f}',
                    'lr': f'{scheduler.get_last_lr()[0]:.2e}',
                    'main': f'{loss_info.get("main_loss", 0.0):.4f}',
                    'consistency': f'{loss_info.get("consistency_loss", 0.0):.4f}',
                    'α': f'{loss_info.get("alpha", 0.0):.2f}'
                }
                train_pbar.set_postfix(progress_info)
                
                if writer is not None:
                    global_step = (epoch - 1) * len(train_loader) + batch_idx
                    writer.add_scalar('Loss/Train_Total', loss.item(), global_step)
                    writer.add_scalar('Loss/Train_Main', loss_info.get('main_loss', 0.0), global_step)
                    writer.add_scalar('Loss/Train_Consistency', loss_info.get('consistency_loss', 0.0), global_step)
                    writer.add_scalar('Learning_Rate', scheduler.get_last_lr()[0], global_step)
                    writer.add_scalar('Loss_Weights/Alpha', loss_info.get('alpha', 0.0), global_step)
            
            if batch_idx % 20 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        if is_distributed:
            train_loss_sum_tensor = torch.tensor(train_loss_sum, device=device)
            train_samples_count_tensor = torch.tensor(train_samples_count, device=device)
            train_main_loss_tensor = torch.tensor(train_main_loss_total, device=device)
            train_consistency_loss_tensor = torch.tensor(train_consistency_loss_total, device=device)
            
            dist.all_reduce(train_loss_sum_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(train_samples_count_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(train_main_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(train_consistency_loss_tensor, op=dist.ReduceOp.SUM)
            
            train_loss_sum = train_loss_sum_tensor.item()
            train_samples_count = train_samples_count_tensor.item()
            train_main_loss_total = train_main_loss_tensor.item()
            train_consistency_loss_total = train_consistency_loss_tensor.item()
        
        avg_train_loss = train_loss_sum / train_samples_count
        avg_train_main_loss = train_main_loss_total / train_samples_count
        avg_train_consistency_loss = train_consistency_loss_total / train_samples_count
        
        val_loss, val_main_loss, val_consistency_loss = validate_with_examples(train_model, val_loader, val_examples, device, rank, world_size, train_tokenizer, epoch)
        
        if not is_distributed or rank == 0:
            print(f"Epoch {epoch}:")
            print(f"  Train - Total: {avg_train_loss:.4f}, Main: {avg_train_main_loss:.4f}, Consistency: {avg_train_consistency_loss:.4f}")
            print(f"  Val   - Total: {val_loss:.4f}, Main: {val_main_loss:.4f}, Consistency: {val_consistency_loss:.4f}")
            
            if writer is not None:
                writer.add_scalar('Loss/Validation_Total', val_loss, epoch)
                writer.add_scalar('Loss/Validation_Main', val_main_loss, epoch)
                writer.add_scalar('Loss/Validation_Consistency', val_consistency_loss, epoch)
                writer.add_scalar('Loss/Train_Avg_Total', avg_train_loss, epoch)
                writer.add_scalar('Loss/Train_Avg_Main', avg_train_main_loss, epoch)
                writer.add_scalar('Loss/Train_Avg_Consistency', avg_train_consistency_loss, epoch)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model_to_save = train_model.module if is_distributed else train_model
                model_to_save.save_pretrained('checkpoints_demo/best_lora_model_adaptive')
                torch.save({
                    'epoch': epoch,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_main_loss': val_main_loss,
                    'val_consistency_loss': val_consistency_loss,
                    'train_loss': avg_train_loss,
                }, 'checkpoints_demo/best_model_info_adaptive.pt')
                print(f"New best model saved! Total Val Loss: {val_loss:.4f}")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    
    if not is_distributed or rank == 0:
        if writer is not None:
            writer.close()
        print(f"\nTraining completed! Best validation loss: {best_val_loss:.4f}")
    
    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Demo: E5 Fine-tuning with Adaptive Weighting Loss')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--epochs', type=int, default=10, help='Total number of epochs')
    parser.add_argument('--no-cache', action='store_true', help='Disable caching of precomputed examples')
    parser.add_argument('--clear-cache', action='store_true', help='Clear existing cache before starting')
    
    args = parser.parse_args()
    
    if args.clear_cache:
        import shutil
        if os.path.exists("cache"):
            shutil.rmtree("cache")
            print("Cache cleared.")
    
    use_cache = not args.no_cache
    
    if use_cache:
        print("Caching enabled - precomputed examples will be saved/loaded from cache")
    else:
        print("Caching disabled - examples will be computed fresh each time")
    
  
    
    train_demo_adaptive(
        resume_from_checkpoint=args.resume,
        total_epochs=args.epochs,
        use_cache=use_cache
    ) 