"""
BookMind — Supervised Instruction Fine-Tuning (SFT) Trainer
Fine-tunes the pretrained BookMindTransformer on OOAD instruction pairs
using assistant-only loss masking on Apple Silicon MPS.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Add project root and models to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "models"))

from slm_model import BookMindTransformer, SLMConfig


def get_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float) -> float:
    """Cosine decay with linear warmup."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step > total_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (base_lr - min_lr)


@torch.no_grad()
def evaluate_sft_loss(model: nn.Module, val_loader: DataLoader, device: torch.device, pad_id: int = 0) -> float:
    """Computes masked loss across validation batches."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for inputs, targets in val_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        logits, _ = model(inputs)
        # Compute loss only on unmasked assistant tokens
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=pad_id,
            reduction="sum",
        )
        mask = (targets != pad_id)
        num_valid = mask.sum().item()

        if num_valid > 0:
            total_loss += loss.item()
            total_tokens += num_valid

    return total_loss / max(1, total_tokens)


def train_sft(
    pretrained_ckpt_path: Path,
    dataset_path: Path,
    output_dir: Path,
    epochs: int = 15,
    batch_size: int = 4,
    base_lr: float = 1.5e-4,
    min_lr: float = 1.5e-5,
    warmup_ratio: float = 0.10,
    max_norm: float = 1.0,
    patience: int = 4,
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
    print(f" BookMind SFT Instruction Fine-Tuning on {device_name}")
    print("=" * 70)

    # 2. Load Pretrained Checkpoint and Verify Compatibility
    assert pretrained_ckpt_path.exists(), f"Pretrained checkpoint not found at {pretrained_ckpt_path}"
    print(f"Loading pretrained weights from: {pretrained_ckpt_path.name}")
    ckpt = torch.load(pretrained_ckpt_path, map_location="cpu", weights_only=False)

    config = ckpt["config"]
    print(f"Verified Model Architecture: {config.n_layer} layers, {config.n_head} heads, dim={config.d_model}, vocab={config.vocab_size}")

    model = BookMindTransformer(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    print("Successfully loaded pretrained state_dict into BookMindTransformer.")

    # 3. Load SFT Dataset Payload
    assert dataset_path.exists(), f"SFT dataset not found at {dataset_path}"
    payload = torch.load(dataset_path, weights_only=False)

    train_inputs = payload["train_inputs"]
    train_targets = payload["train_targets"]
    val_inputs = payload["val_inputs"]
    val_targets = payload["val_targets"]
    test_inputs = payload["test_inputs"]
    test_targets = payload["test_targets"]
    pad_id = payload["pad_id"]

    train_ds = TensorDataset(train_inputs, train_targets)
    val_ds = TensorDataset(val_inputs, val_targets)
    test_ds = TensorDataset(test_inputs, test_targets)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    print(f"\nSFT Dataset Splits: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")
    print(f"Batch Size: {batch_size} | Training Epochs: {epochs} | Early Stopping Patience: {patience}")

    # Initial zero-shot SFT loss
    init_val_loss = evaluate_sft_loss(model, val_loader, device, pad_id=pad_id)
    print(f"Initial SFT Validation Loss (Pretrained Baseline): {init_val_loss:.4f}\n")

    # 4. Training Loop Setup
    total_steps = epochs * len(train_loader)
    warmup_steps = int(total_steps * warmup_ratio)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)

    history = {
        "pretrained_checkpoint": str(pretrained_ckpt_path.name),
        "initial_val_loss": round(init_val_loss, 4),
        "epochs": epochs,
        "batch_size": batch_size,
        "base_lr": base_lr,
        "metrics": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    start_time = time.time()
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        total_tokens = 0
        t0 = time.time()

        for inputs, targets in train_loader:
            global_step += 1
            lr = get_lr(global_step, warmup_steps, total_steps, base_lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits, _ = model(inputs)

            # Assistant-only loss: compute cross-entropy on unmasked positions
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=pad_id,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            optimizer.step()

            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_loader)
        val_loss = evaluate_sft_loss(model, val_loader, device, pad_id=pad_id)
        epoch_time = time.time() - t0

        process = psutil.Process()
        rss_mb = process.memory_info().rss / (1024 * 1024)
        mps_mb = torch.mps.current_allocated_memory() / (1024 * 1024) if device.type == "mps" else 0.0

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            best_path = output_dir / "bookmind_sft_best.pt"
            torch.save({
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "config": config,
                "val_loss": val_loss,
                "train_loss": avg_train_loss,
                "pretrained_source": str(pretrained_ckpt_path.name),
            }, best_path)
        else:
            patience_counter += 1

        record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "lr": round(lr, 6),
            "time_sec": round(epoch_time, 2),
            "rss_mb": round(rss_mb, 1),
            "is_best": is_best,
        }
        history["metrics"].append(record)

        best_mark = " [* BEST SFT]" if is_best else ""
        print(
            f"Epoch {epoch:2d}/{epochs} | Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Time: {epoch_time:.2f}s | "
            f"RAM: {rss_mb:.0f}MB{best_mark}"
        )

        if patience_counter >= patience:
            print(f"\n[Early Stopping Triggered] No improvement in validation loss for {patience} consecutive epochs.")
            break

    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print(f" SFT Fine-Tuning Complete in {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f" Best Validation Loss: {best_val_loss:.4f} at Epoch {best_epoch}")
    print("=" * 70)

    # 5. Evaluate on Held-Out Test Split
    print("\n--- Evaluating Best SFT Checkpoint on Held-Out Test Set ---")
    best_ckpt = torch.load(output_dir / "bookmind_sft_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss = evaluate_sft_loss(model, test_loader, device, pad_id=pad_id)
    print(f"Held-Out Test Loss (SFT Model): {test_loss:.4f}")

    # Save final checkpoint & history
    final_path = output_dir / "bookmind_sft_final.pt"
    torch.save({
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "config": config,
        "val_loss": val_loss,
        "test_loss": test_loss,
        "train_loss": avg_train_loss,
    }, final_path)

    history["best_epoch"] = best_epoch
    history["best_val_loss"] = round(best_val_loss, 4)
    history["test_loss"] = round(test_loss, 4)
    history["total_time_seconds"] = round(total_time, 2)

    with open(output_dir / "sft_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Saved Best SFT Checkpoint : {output_dir / 'bookmind_sft_best.pt'}")
    print(f"Saved Final SFT Checkpoint: {final_path}")
    print(f"Saved SFT History         : {output_dir / 'sft_history.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    pretrain_ckpt = base_dir / "models" / "checkpoints" / "bookmind_pretrain_best.pt"
    dataset_file = base_dir / "data" / "sft_dataset.pt"
    out_dir = base_dir / "models" / "checkpoints"

    train_sft(
        pretrained_ckpt_path=pretrain_ckpt,
        dataset_path=dataset_file,
        output_dir=out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
