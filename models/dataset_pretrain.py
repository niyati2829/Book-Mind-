"""
BookMind — Pretraining Dataset Pipeline
Tokenizes all 501 pages of the OOAD textbook in document order,
creates non-overlapping causal sequences (length 256),
and prepares clean, leak-free train/validation splits.
"""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset


class CausalTextDataset(Dataset):
    """PyTorch Dataset yielding (input_ids, target_ids) for causal next-token prediction."""

    def __init__(self, sequences: torch.Tensor):
        # sequences is of shape (N, 257)
        self.inputs = sequences[:, :-1].clone()   # (N, 256)
        self.targets = sequences[:, 1:].clone()   # (N, 256)

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.targets[idx]


def build_pretrain_dataset(
    data_file: Path,
    tokenizer_path: Path,
    output_path: Path,
    seq_len: int = 256,
    val_split: float = 0.10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Tokenizes textbook pages, partitions into causal blocks, and saves train/val tensors."""
    assert data_file.exists(), f"Extracted pages not found: {data_file}"
    assert tokenizer_path.exists(), f"Tokenizer not found: {tokenizer_path}"

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    vocab_size = tokenizer.get_vocab_size()

    print(f"Tokenizing pages from: {data_file}")
    all_token_ids = []

    with open(data_file, "r", encoding="utf-8") as f:
        page_count = 0
        for line in f:
            rec = json.loads(line)
            text = rec.get("text", "").strip()
            if not text:
                continue
            enc = tokenizer.encode(text)
            # Add BOS and EOS around each page text
            page_tokens = [bos_id] + enc.ids + [eos_id]
            all_token_ids.extend(page_tokens)
            page_count += 1

    total_tokens = len(all_token_ids)
    print(f"Processed {page_count} textbook pages.")
    print(f"Total token stream length (including BOS/EOS): {total_tokens:,} tokens")

    # Chunk into non-overlapping blocks of length seq_len + 1 (257)
    block_size = seq_len + 1
    num_blocks = total_tokens // block_size
    usable_tokens = num_blocks * block_size

    tokens_tensor = torch.tensor(all_token_ids[:usable_tokens], dtype=torch.long)
    sequences = tokens_tensor.view(num_blocks, block_size)

    # Deterministic split without leakage
    torch.manual_seed(seed)
    # Temporal / document-order split (first 90% train, last 10% val)
    val_count = max(1, int(num_blocks * val_split))
    train_count = num_blocks - val_count

    train_seqs = sequences[:train_count].clone()
    val_seqs = sequences[train_count:].clone()

    # Sanity checks
    assert train_seqs.max().item() < vocab_size, f"Token ID out of bounds in train: {train_seqs.max()}"
    assert val_seqs.max().item() < vocab_size, f"Token ID out of bounds in val: {val_seqs.max()}"
    assert train_seqs.min().item() >= 0, "Negative token ID found in train"
    assert val_seqs.min().item() >= 0, "Negative token ID found in val"

    payload = {
        "train_sequences": train_seqs,
        "val_sequences": val_seqs,
        "total_tokens": total_tokens,
        "vocab_size": vocab_size,
        "seq_len": seq_len,
        "page_count": page_count,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)

    print(f"\nSaved dataset payload to: {output_path}")
    print(f"Train Sequences: {train_seqs.shape[0]} (Tokens: {train_seqs.numel():,})")
    print(f"Val Sequences  : {val_seqs.shape[0]} (Tokens: {val_seqs.numel():,})")
    print(f"Each Sequence Length: {block_size} (Input: {seq_len}, Target: {seq_len})")

    return payload


if __name__ == "__main__":
    from typing import Any
    base_dir = Path(__file__).resolve().parent.parent
    data_file = base_dir / "data" / "extracted_pages.jsonl"
    tok_path = base_dir / "models" / "tokenizer" / "tokenizer.json"
    out_path = base_dir / "data" / "pretrain_dataset.pt"

    build_pretrain_dataset(data_file, tok_path, out_path, seq_len=256)
