"""
Example configuration for training a character-level Mamba model on Shakespeare.
This is similar to train_shakespeare_char.py but uses Mamba architecture instead of transformers.
"""

# Model architecture - using Mamba instead of transformer
use_mamba = True  # Enable Mamba architecture
d_state = 16      # SSM state dimension
d_conv = 4        # Convolution kernel size
expand = 2        # Expansion factor in Mamba blocks

# Model size
n_layer = 6
n_head = 6  # Not used in Mamba but kept for compatibility
n_embd = 384
dropout = 0.2

# I/O
out_dir = 'out-shakespeare-char-mamba'
eval_interval = 250
eval_iters = 200
log_interval = 10

# We expect to overfit on this small dataset, so only save when val improves
always_save_checkpoint = False

# Data
dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256  # Context length

# Optimizer
learning_rate = 1e-3
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 100

# System
device = 'cuda'  # or 'cpu'
compile = False  # Mamba might not be fully compatible with torch.compile yet
