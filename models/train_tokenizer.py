"""
BookMind — Custom BPE Tokenizer Trainer
Trains a domain-specific 2048-token ByteLevel BPE tokenizer
strictly using the extracted OOAD textbook corpus.
"""

import json
import os
from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


SPECIAL_TOKENS = [
    "<|pad|>",
    "<|unk|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|context|>",
]


def train_ooad_tokenizer(
    data_file: Path,
    output_dir: Path,
    vocab_size: int = 2048,
) -> Tokenizer:
    """Trains and serializes a 2048-vocab BPE tokenizer from textbook pages."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Initialize ByteLevel BPE
    tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )

    # 2. Generator over all extracted textbook pages
    def text_iterator():
        with open(data_file, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                text = rec.get("text", "").strip()
                if text:
                    yield text

    print(f"Training BPE tokenizer on {data_file} with target vocab_size={vocab_size}...")
    tokenizer.train_from_iterator(text_iterator(), trainer=trainer)

    # 3. Save tokenizer model and metadata
    tokenizer_json_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_json_path))

    # Save vocab mapping
    vocab = tokenizer.get_vocab()
    with open(output_dir / "vocab.json", "w", encoding="utf-8") as vf:
        json.dump(vocab, vf, indent=2)

    # Save special tokens mapping
    special_tokens_map = {tok: tokenizer.token_to_id(tok) for tok in SPECIAL_TOKENS}
    with open(output_dir / "special_tokens.json", "w", encoding="utf-8") as sf:
        json.dump(special_tokens_map, sf, indent=2)

    print(f"Tokenizer saved to: {tokenizer_json_path}")
    print(f"Actual vocabulary size: {tokenizer.get_vocab_size()} tokens")
    print(f"Special tokens registered: {special_tokens_map}")

    return tokenizer


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data" / "extracted_pages.jsonl"
    out_dir = base_dir / "models" / "tokenizer"

    train_ooad_tokenizer(data_path, out_dir, vocab_size=2048)
