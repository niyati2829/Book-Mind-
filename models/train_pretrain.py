

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add project root and models to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "models"))

from dataset_pretrain import CausalTextDataset
from slm_model import BookMindTransformer, SLMConfig


def get_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float) -> float:
    """Computes learning rate with linear warmup and cosine decay."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step > total_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (base_lr - min_lr)


@torch.no_grad()
def evaluate_loss(model: nn.Module, val_loader: DataLoader, device: torch.device) -> float:
    """Computes average validation loss across validation batches."""
    model.eval()
    total_loss = 0.0
    count = 0
    for inputs, targets in val_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        _, loss = model(inputs, targets=targets)
        total_loss += loss.item() * inputs.size(0)
        count += inputs.size(0)
    return total_loss / max(1, count)


def train_slm(
    dataset_path: Path,
    output_dir: Path,
    epochs: int = 10,
    batch_size: int = 8,
    base_lr: float = 5e-4,
    min_lr: float = 5e-5,
    warmup_ratio: float = 0.05,
    max_norm: float = 1.0,
    weight_decay: float = 0.01,
    test_run: bool = False,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Device Selection
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        device_name = "Apple Silicon MPS (Metal)"
    else:
        device = torch.device("cpu")
        device_name = "CPU Fallback"

    print("=" * 70)
    print(f" BookMind Pretraining Pipeline on {device_name}")
    print("=" * 70)

    # 2. Load Dataset Payload
    assert dataset_path.exists(), f"Dataset not found at {dataset_path}"
    print(f"Loading pretraining payload: {dataset_path}")
    payload = torch.load(dataset_path)

    train_seqs = payload["train_sequences"]
    val_seqs = payload["val_sequences"]
    vocab_size = payload["vocab_size"]
    seq_len = payload["seq_len"]

    train_dataset = CausalTextDataset(train_seqs)
    val_dataset = CausalTextDataset(val_seqs)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"Train Dataset: {len(train_dataset)} sequences ({train_seqs.numel():,} tokens)")
    print(f"Val Dataset  : {len(val_dataset)} sequences ({val_seqs.numel():,} tokens)")

    # 3. Initialize Model (Random Weights)
    config = SLMConfig(
        vocab_size=vocab_size,
        max_seq_len=seq_len,
        d_model=256,
        n_layer=4,
        n_head=4,
        d_ff=768,
        dropout=0.1,
        tie_weights=True,
    )
    model = BookMindTransformer(config).to(device)
    print(f"Initialized BookMindTransformer ({model.get_num_params():,} parameters)")

    # 4. Small-batch sanity test mode
    if test_run:
        print("\n--- Running Small-Batch Sanity Test (3 steps) ---")
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
        test_inputs, test_targets = next(iter(train_loader))
        test_inputs = test_inputs.to(device)
        test_targets = test_targets.to(device)

        initial_loss = None
        for step in range(3):
            optimizer.zero_grad()
            _, loss = model(test_inputs, targets=test_targets)
            loss.backward()
            optimizer.step()
            if step == 0:
                initial_loss = loss.item()
            print(f"  Sanity Step {step+1}: Loss = {loss.item():.4f}")

        assert loss.item() < initial_loss, "Sanity test failed: loss did not decrease on single batch"
        print("[PASS] Sanity test passed. Gradients propagated and loss decreased.")
        return

    # 5. Full Training Setup
    total_steps = epochs * len(train_loader)
    warmup_steps = int(total_steps * warmup_ratio)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)

    print(f"\nTraining Plan: {epochs} Epochs | {total_steps} Total Steps | Batch Size: {batch_size}")
    print(f"Learning Rate: {base_lr} -> {min_lr} (Warmup: {warmup_steps} steps)")

    history = {
        "config": asdict(config) if hasattr(config, "__dataclass_fields__") else dict(config.__dict__),
        "epochs": epochs,
        "batch_size": batch_size,
        "total_steps": total_steps,
        "metrics": [],
    }

    best_val_loss = float("inf")
    start_time = time.time()
    global_step = 0

    # Initial zero-shot validation loss before any training
    init_val_loss = evaluate_loss(model, val_loader, device)
    print(f"Initial Validation Loss (Untrained): {init_val_loss:.4f}\n")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch_idx, (inputs, targets) in enumerate(train_loader, 1):
            global_step += 1
            # Adjust learning rate
            lr = get_lr(global_step, warmup_steps, total_steps, base_lr, min_lr)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            _, loss = model(inputs, targets=targets)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            optimizer.step()

            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_loader)
        val_loss = evaluate_loss(model, val_loader, device)
        epoch_time = time.time() - t0

        # Memory telemetry
        process = psutil.Process()
        rss_mb = process.memory_info().rss / (1024 * 1024)
        mps_mb = torch.mps.current_allocated_memory() / (1024 * 1024) if device.type == "mps" else 0.0

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_path = output_dir / "bookmind_pretrain_best.pt"
            torch.save({
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "config": config,
                "val_loss": val_loss,
                "train_loss": avg_train_loss,
            }, best_path)

        record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "lr": round(lr, 6),
            "epoch_time_sec": round(epoch_time, 2),
            "rss_mb": round(rss_mb, 1),
            "mps_allocated_mb": round(mps_mb, 1),
            "is_best": is_best,
        }
        history["metrics"].append(record)

        best_mark = " [* BEST]" if is_best else ""
        print(
            f"Epoch {epoch:2d}/{epochs} | Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Time: {epoch_time:.2f}s | "
            f"RAM: {rss_mb:.0f}MB | MPS: {mps_mb:.0f}MB{best_mark}"
        )

    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print(f" Pretraining Complete in {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f" Best Validation Loss: {best_val_loss:.4f}")
    print("=" * 70)

    # Save final checkpoint and history
    final_path = output_dir / "bookmind_pretrain_final.pt"
    torch.save({
        "epoch": epochs,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "config": config,
        "val_loss": val_loss,
        "train_loss": avg_train_loss,
    }, final_path)

    history_path = output_dir / "pretrain_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Saved Best Checkpoint : {output_dir / 'bookmind_pretrain_best.pt'}")
    print(f"Saved Final Checkpoint: {final_path}")
    print(f"Saved Training History: {history_path}")


if __name__ == "__main__":
    from dataclasses import asdict
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--test-run", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    ds_path = base_dir / "data" / "pretrain_dataset.pt"
    out_dir = base_dir / "models" / "checkpoints"

    train_slm(
        dataset_path=ds_path,
        output_dir=out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_run=args.test_run,
    )
