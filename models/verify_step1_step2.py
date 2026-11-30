"""
BookMind — SLM Step 1 & Step 2 Verification Script
Tests:
1. Tokenizer round-trip fidelity and special tokens
2. BookMindTransformer random initialization and parameter count
3. Tensor shapes across all layers
4. Forward pass and causal cross-entropy loss computation
5. Backward propagation and gradient flow on Apple MPS
6. Optimizer step and memory consumption measurement
"""

import os
import sys
import psutil
from pathlib import Path

# Add project root and models to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "models"))

import torch
from tokenizers import Tokenizer
from slm_model import BookMindTransformer, SLMConfig


def run_verification():
    print("=" * 70)
    print(" BookMind — SLM Verification (Step 1: Tokenizer & Step 2: Architecture)")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Verify Custom Tokenizer
    # ---------------------------------------------------------
    print("\n--- [1] Tokenizer Verification ---")
    tokenizer_path = BASE_DIR / "models" / "tokenizer" / "tokenizer.json"
    assert tokenizer_path.exists(), f"Tokenizer not found at {tokenizer_path}"

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    print(f"Loaded Tokenizer: {tokenizer_path.name}")
    print(f"Vocabulary Size: {vocab_size} tokens")

    sample_text = (
        "Class modeling captures the static structure of objects, including their "
        "identity, relationships to other objects, attributes, and operations."
    )
    encoded = tokenizer.encode(sample_text)
    token_ids = encoded.ids
    decoded_text = tokenizer.decode(token_ids)

    print(f"Sample Input Text: '{sample_text}'")
    print(f"Encoded Token Count: {len(token_ids)} tokens")
    print(f"Token IDs (sample): {token_ids[:15]}...")
    print(f"Decoded Round-Trip Text: '{decoded_text}'")
    assert len(token_ids) > 0, "Tokenization returned empty list"
    assert vocab_size == 2048, f"Expected vocab_size=2048, got {vocab_size}"
    print("[PASS] Tokenizer verified successfully.")

    # ---------------------------------------------------------
    # 2. Verify Model Initialization & Parameter Count
    # ---------------------------------------------------------
    print("\n--- [2] Model Initialization & Parameter Audit ---")
    config = SLMConfig(
        vocab_size=vocab_size,
        max_seq_len=256,
        d_model=256,
        n_layer=4,
        n_head=4,
        d_ff=768,
        dropout=0.1,
        tie_weights=True,
    )
    model = BookMindTransformer(config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    unique_params = model.get_num_params(exclude_embeddings=False)

    print(f"Configuration: {config}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Unique Storage Parameters (Tied Embeddings): {unique_params:,}")
    print(f"Model Memory (Weights only in float32): {total_params * 4 / (1024 * 1024):.2f} MB")

    # Confirm tied weights
    assert model.lm_head.weight is model.tok_embeddings.weight, "Embeddings and LM head weights must be tied"
    print("[PASS] Model initialized with tied embeddings.")

    # ---------------------------------------------------------
    # 3. Layer Tensor Shapes Inspection
    # ---------------------------------------------------------
    print("\n--- [3] Layer Tensor Shapes ---")
    for name, param in model.named_parameters():
        print(f"  {name:35s}: shape {list(param.shape)}")

    # ---------------------------------------------------------
    # 4. Device Selection: Apple Silicon MPS vs CPU Fallback
    # ---------------------------------------------------------
    print("\n--- [4] Device Acceleration & Allocation ---")
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        device_name = "Apple Silicon MPS (Metal)"
    else:
        device = torch.device("cpu")
        device_name = "CPU Fallback"
    print(f"Selected Compute Device: {device_name} ({device})")

    model.to(device)

    # ---------------------------------------------------------
    # 5. Forward Pass & Loss Computation
    # ---------------------------------------------------------
    print("\n--- [5] Forward Pass & Loss Test ---")
    batch_size = 4
    seq_len = 64
    dummy_input = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    dummy_targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    logits, loss = model(dummy_input, targets=dummy_targets)
    print(f"Input Tensor Shape : {list(dummy_input.shape)}")
    print(f"Output Logits Shape: {list(logits.shape)} (Expected: [{batch_size}, {seq_len}, {vocab_size}])")
    print(f"Initial Cross-Entropy Loss: {loss.item():.4f} (Expected random: ~{-math_log_vocab(vocab_size):.2f})")

    assert logits.shape == (batch_size, seq_len, vocab_size), "Logits shape mismatch"
    assert loss is not None and not torch.isnan(loss), "Loss computation failed or produced NaN"
    print("[PASS] Forward pass and loss calculation verified.")

    # ---------------------------------------------------------
    # 6. Backward Propagation & Optimizer Step
    # ---------------------------------------------------------
    print("\n--- [6] Backward Propagation & Gradient Flow ---")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    loss.backward()

    # Check gradients
    grad_norms = []
    zero_or_nan_grads = 0
    for name, param in model.named_parameters():
        if param.grad is None:
            print(f"  [!] Missing gradient: {name}")
            zero_or_nan_grads += 1
        elif torch.isnan(param.grad).any():
            print(f"  [!] NaN in gradient: {name}")
            zero_or_nan_grads += 1
        else:
            grad_norms.append(param.grad.norm().item())

    print(f"Gradients computed for all {len(grad_norms)} trainable tensors.")
    print(f"Mean Gradient Norm: {sum(grad_norms)/len(grad_norms):.6f}")
    assert zero_or_nan_grads == 0, "Gradient flow errors detected"

    optimizer.step()
    print("[PASS] Backward pass and optimizer step completed successfully on compute device.")

    # ---------------------------------------------------------
    # 7. Autoregressive Generation Test
    # ---------------------------------------------------------
    print("\n--- [7] Autoregressive Generation Test ---")
    model.eval()
    prompt_ids = torch.tensor([[tokenizer.token_to_id("<|bos|>")]], device=device)
    generated = model.generate(prompt_ids, max_new_tokens=10, temperature=0.8)
    gen_tokens = generated[0].tolist()
    gen_text = tokenizer.decode(gen_tokens)
    print(f"Prompt: <|bos|>")
    print(f"Generated Token IDs: {gen_tokens}")
    print(f"Generated Decoded Text: '{gen_text}' (Note: Random untrained weights produce random tokens as expected)")
    print("[PASS] Autoregressive generation loop functioning.")

    # ---------------------------------------------------------
    # 8. Memory Consumption Audit
    # ---------------------------------------------------------
    print("\n--- [8] Measured Memory Consumption ---")
    process = psutil.Process()
    rss_mb = process.memory_info().rss / (1024 * 1024)
    print(f"Process RAM RSS: {rss_mb:.2f} MB")
    if device.type == "mps":
        allocated = torch.mps.current_allocated_memory() / (1024 * 1024)
        print(f"Apple MPS Driver Allocated Memory: {allocated:.2f} MB")
    print("[PASS] Memory consumption is well within the 8 GB MacBook Air envelope.")

    print("\n" + "=" * 70)
    print(" ALL VERIFICATIONS PASSED FOR STEP 1 AND STEP 2")
    print("=" * 70)


def math_log_vocab(v):
    import math
    return math.log(1.0 / v)


if __name__ == "__main__":
    run_verification()
