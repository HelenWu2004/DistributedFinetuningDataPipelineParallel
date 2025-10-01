# Multi-GPU Fine-tuning Demo Scripts

This repository contains demo scripts for multi-GPU fine-tuning of embedding models using different strategies.

## Scripts Overview

### 1. `multi_gpu_ft_NVEmbed_mp.py` - NV-Embed-v2 with Model Parallelism

**Model**: NVIDIA NV-Embed-v2  
**Strategy**: Model Parallelism  
**Key Features**:
- Model parallelism across multiple GPUs using `accelerate` library
- Custom `<subtract>` token addition
- Selective fine-tuning (embedding layer + last transformer layer)
- Memory-efficient training techniques

**Multi-GPU Strategies**:
- **Model Parallel (default)**: Splits model layers across different GPUs
- **Data Parallel**: Replicates model on each GPU, splits batch across GPUs  
- **Single GPU**: Fallback for single GPU systems

**Usage**:
```bash
# Single GPU or multiple training
python multi_gpu_ft_NVEmbed_mp.py

# Multi-GPU training with torchrun
torchrun --nproc_per_node=2 multi_gpu_ft_NVEmbed_mp.py

# With specific GPU devices and network configuration
torchrun --nproc_per_node=2 --nnodes=1 --node_rank=0 --master_addr=localhost --master_port=29500 multi_gpu_ft_NVEmbed_mp.py
```

### 2. `multi_gpu_ft_E5_ddp.py` - E5-Mistral with Distributed Data Parallel

**Model**: intfloat/e5-mistral-7b-instruct  
**Strategy**: Distributed Data Parallel (DDP)  
**Key Features**:
- Distributed training across multiple GPUs using `torchrun`
- LoRA fine-tuning for parameter efficiency
- Adaptive weighting loss function
- Caching system for precomputed embeddings

**Usage**:
```bash
# Single GPU training
python multi_gpu_ft_E5_ddp.py

# Multi-GPU training with torchrun
torchrun --nproc_per_node=2 multi_gpu_ft_E5_ddp.py

# 4-GPU training
torchrun --nproc_per_node=4 multi_gpu_ft_E5_ddp.py

# With custom parameters & Resume from checkpoint
torchrun --nproc_per_node=2 multi_gpu_ft_E5_ddp.py --epochs 20 --no-cache --resume checkpoints_demo/best_lora_model_adaptive

# Clear cache and start fresh
torchrun --nproc_per_node=2 multi_gpu_ft_E5_ddp.py --clear-cache
```

**Parameters Explained:**
- `--nproc_per_node=2`: Launch 2 processes (one per GPU) on this node
- `--nnodes=1`: Use 1 node (single machine)
- `--node_rank=0`: This node is rank 0 (master node)
- `--master_addr=localhost`: Master node address
- `--master_port=29500`: Port for process communication

## TensorBoard Monitoring

### Starting TensorBoard:
```bash
# Start TensorBoard server
tensorboard --logdir logs --port 6006 --host 0.0.0.0 --reload_interval 5
```

## Requirements

### Common Requirements
- PyTorch with CUDA support
- Multiple GPUs (2+ recommended for multi-GPU training)
- transformers library
- accelerate library

### NV-Embed-v2 Specific
- NVIDIA NV-Embed-v2 model
- Memory optimization for large models

### E5-Mistral Specific  
- intfloat/e5-mistral-7b-instruct model
- peft library for LoRA
- torch.distributed for DDP

## Multi-GPU Strategies Explained

### Model Parallelism (NV-Embed-v2)
- **Best for**: Large models that don't fit on single GPU
- **Implementation**: Uses `accelerate` library with `device_map="balanced"`
- **Advantage**: Can handle models larger than single GPU memory
- **Disadvantage**: More complex setup, potential communication overhead

### Data Parallelism (E5-Mistral)
- **Best for**: Models that fit on single GPU but need larger batch sizes
- **Implementation**: Uses `torch.nn.parallel.DistributedDataParallel`
- **Advantage**: Simple setup, good for scaling batch size
- **Disadvantage**: Requires model to fit in single GPU memory

## Training Features

### NV-Embed-v2 Features
- **Selective Fine-tuning**: Only trains embedding layer + last transformer layer
- **Custom Token**: Adds `<subtract>` token for query refinement
- **EOS Pooling**: Uses end-of-sequence token pooling (NV-Embed-v2 default is main pool)
- **Memory Optimization**: Gradient checkpointing, mixed precision

### E5-Mistral Features
- **LoRA Fine-tuning**: Parameter-efficient fine-tuning with LoRA
- **Adaptive Weighting**: Dynamic loss weighting based on relative magnitudes
- **Caching System**: Saves/loads precomputed embeddings for efficiency
- **Distributed Training**: Full DDP implementation with proper synchronization


## Model Comparison

| Aspect | NV-Embed-v2 | E5-Mistral |
|--------|-------------|------------|
| **Model Size** | Large (NV-Embed-v2) | Large (7B parameters) |
| **Strategy** | Model Parallelism | Data Parallelism |
| **Fine-tuning** | Selective | LoRA |
| **Memory** | High | Moderate |
| **Speed** | Slower (model parallel) | Faster (data parallel) |
| **Use Case** | Large embedding models | Efficient fine-tuning |

## License

This code is provided for educational and research purposes. 

**Note**: The underlying models have their own licenses:
- NV-Embed-v2: [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use only)
- E5-Mistral-7B-Instruct: [MIT License](https://opensource.org/licenses/MIT) (commercial use allowed)

Please ensure compliance with the respective model licenses when using this code.
