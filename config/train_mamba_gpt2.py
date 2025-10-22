"""
Example configuration for training a Mamba model at GPT-2 scale.
This uses Mamba architecture instead of transformer attention.
"""

# Model architecture - using Mamba instead of transformer
use_mamba = True   # Enable Mamba architecture
d_state = 16       # SSM state dimension (can increase for larger models)
d_conv = 4         # Convolution kernel size
expand = 2         # Expansion factor in Mamba blocks

# GPT-2 (124M) equivalent size
n_layer = 12
n_head = 12  # Not used in Mamba but kept for compatibility
n_embd = 768
dropout = 0.0  # Usually no dropout for pretraining

# I/O
out_dir = 'out-mamba'
eval_interval = 1000
eval_iters = 200
log_interval = 10
always_save_checkpoint = True

# Data
dataset = 'openwebtext'
gradient_accumulation_steps = 40  # Simulate larger batch
batch_size = 12
block_size = 1024  # Context length

# AdamW optimizer
learning_rate = 6e-4
max_iters = 600000
lr_decay_iters = 600000
min_lr = 6e-5
beta2 = 0.95
warmup_iters = 2000

# System
device = 'cuda'
compile = False  # Mamba might not be fully compatible with torch.compile yet

# DDP settings (multi-GPU)
backend = 'nccl'
