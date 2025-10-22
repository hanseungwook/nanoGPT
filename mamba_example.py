"""
Mamba Architecture Usage Examples
==================================

This file demonstrates how to use the Mamba architecture implementation in nanoGPT.

Mamba is a selective state-space model that provides an alternative to transformer
attention mechanisms, offering linear complexity in sequence length.

Example 1: Create a simple Mamba model
----------------------------------------
"""

from model import GPT, GPTConfig

# Create a Mamba configuration
config = GPTConfig(
    block_size=1024,
    vocab_size=50304,
    n_layer=12,
    n_embd=768,
    dropout=0.0,
    bias=False,
    use_mamba=True,    # Enable Mamba architecture
    d_state=16,        # SSM state dimension (typical: 16-64)
    d_conv=4,          # Convolution kernel size (typical: 4)
    expand=2           # Expansion factor (typical: 2)
)

# Create model
model = GPT(config)
print(f"Mamba model created with {model.get_num_params()/1e6:.2f}M parameters")

"""
Example 2: Training with Mamba
--------------------------------

To train a Mamba model, use one of the provided config files:

1. For character-level Shakespeare:
   $ python train.py config/train_mamba_char.py

2. For GPT-2 scale on OpenWebText:
   $ python train.py config/train_mamba_gpt2.py

Example 3: Switching between Transformer and Mamba
---------------------------------------------------

You can easily switch between transformer and Mamba architectures by changing
the use_mamba flag in your config:

For Transformer:
    use_mamba = False

For Mamba:
    use_mamba = True
    d_state = 16
    d_conv = 4
    expand = 2

Example 4: Hyperparameter tuning for Mamba
-------------------------------------------

Key Mamba hyperparameters to tune:

- d_state: SSM state dimension
  * Smaller (8-16): Faster, less capacity
  * Larger (32-64): More capacity, slower
  * Default: 16

- d_conv: Local convolution kernel size
  * Captures local dependencies
  * Typical values: 2-8
  * Default: 4

- expand: Channel expansion factor
  * Controls model width
  * Typical values: 1-4
  * Default: 2

Example 5: Comparison
---------------------

Architecture comparison for same model size (12 layers, 768 dim):

Transformer (GPT-2 124M):
    - Uses multi-head self-attention
    - O(n²) complexity in sequence length
    - Better for tasks requiring long-range attention

Mamba (Selective SSM):
    - Uses state-space models
    - O(n) complexity in sequence length
    - More efficient for long sequences
    - Selective mechanism allows content-aware reasoning

Notes:
------
1. Mamba models may not be compatible with torch.compile() initially
2. Training dynamics might differ from transformers
3. Position embeddings are included but may not be necessary for pure Mamba
4. The implementation uses a simplified but functional SSM scan
"""

if __name__ == "__main__":
    print(__doc__)
    print("\nTo get started, run:")
    print("  python train.py config/train_mamba_char.py")
