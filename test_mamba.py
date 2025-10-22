"""
Test script for Mamba architecture implementation
"""

import torch
from model import GPT, GPTConfig

def test_mamba_forward():
    """Test that Mamba model can perform forward pass"""
    print("Testing Mamba architecture...")

    # Create a small Mamba config for testing
    config = GPTConfig(
        block_size=256,
        vocab_size=1024,
        n_layer=4,
        n_head=4,  # Not used in Mamba but kept for compatibility
        n_embd=128,
        dropout=0.0,
        bias=False,
        use_mamba=True,  # Enable Mamba
        d_state=16,
        d_conv=4,
        expand=2
    )

    # Create model
    model = GPT(config)
    print(f"Created Mamba model with {model.get_num_params()/1e6:.2f}M parameters")

    # Test forward pass
    batch_size = 2
    seq_len = 64

    # Create dummy input
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    # Forward pass
    print(f"Testing forward pass with input shape: {idx.shape}")
    logits, loss = model(idx, targets)

    print(f"Output logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")

    assert logits.shape == (batch_size, seq_len, config.vocab_size), "Incorrect output shape"
    assert loss is not None, "Loss should not be None"

    print("✓ Forward pass successful!")

    # Test generation
    print("\nTesting generation...")
    model.eval()
    with torch.no_grad():
        start_ids = torch.randint(0, config.vocab_size, (1, 10))
        generated = model.generate(start_ids, max_new_tokens=20, temperature=1.0, top_k=10)
        print(f"Generated sequence shape: {generated.shape}")
        assert generated.shape == (1, 30), "Incorrect generated shape"

    print("✓ Generation successful!")

    return True

def test_transformer_vs_mamba():
    """Compare parameter counts between transformer and Mamba"""
    print("\n" + "="*50)
    print("Comparing Transformer vs Mamba architectures")
    print("="*50)

    config_base = {
        'block_size': 256,
        'vocab_size': 1024,
        'n_layer': 4,
        'n_head': 4,
        'n_embd': 128,
        'dropout': 0.0,
        'bias': False,
    }

    # Test transformer
    config_transformer = GPTConfig(**config_base, use_mamba=False)
    model_transformer = GPT(config_transformer)
    transformer_params = model_transformer.get_num_params()

    # Test Mamba
    config_mamba = GPTConfig(**config_base, use_mamba=True, d_state=16, d_conv=4, expand=2)
    model_mamba = GPT(config_mamba)
    mamba_params = model_mamba.get_num_params()

    print(f"\nTransformer parameters: {transformer_params/1e6:.2f}M")
    print(f"Mamba parameters: {mamba_params/1e6:.2f}M")
    print(f"Difference: {(mamba_params - transformer_params)/1e6:.2f}M ({(mamba_params/transformer_params - 1)*100:.1f}%)")

    return True

if __name__ == "__main__":
    try:
        test_mamba_forward()
        test_transformer_vs_mamba()
        print("\n" + "="*50)
        print("All tests passed! ✓")
        print("="*50)
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()
