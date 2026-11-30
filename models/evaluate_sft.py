"""
BookMind — SFT vs Pretrain Evaluation on Held-Out Test Questions
Compares generation behavior between the pretrained checkpoint and the SFT checkpoint.
"""

import json
import sys
from pathlib import Path

# Add project root and models to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "models"))

import torch
from tokenizers import Tokenizer
from slm_model import BookMindTransformer, SLMConfig


def evaluate_comparisons():
    pretrain_ckpt_path = BASE_DIR / "models" / "checkpoints" / "bookmind_pretrain_best.pt"
    sft_ckpt_path = BASE_DIR / "models" / "checkpoints" / "bookmind_sft_best.pt"
    tokenizer_path = BASE_DIR / "models" / "tokenizer" / "tokenizer.json"
    dataset_path = BASE_DIR / "data" / "sft_dataset.pt"

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    sft_data = torch.load(dataset_path, weights_only=False)
    test_samples = sft_data["test_samples"]

    # Load Pretrained Model
    pretrain_ckpt = torch.load(pretrain_ckpt_path, map_location="cpu", weights_only=False)
    model_pretrain = BookMindTransformer(pretrain_ckpt["config"])
    model_pretrain.load_state_dict(pretrain_ckpt["model_state_dict"])
    model_pretrain.eval()

    # Load SFT Model
    sft_ckpt = torch.load(sft_ckpt_path, map_location="cpu", weights_only=False)
    model_sft = BookMindTransformer(sft_ckpt["config"])
    model_sft.load_state_dict(sft_ckpt["model_state_dict"])
    model_sft.eval()

    print("=" * 70)
    print(" SFT vs Pretrained Model Comparison on Held-Out Test Questions")
    print("=" * 70)

    for idx, sample in enumerate(test_samples[:3], 1):
        q = sample["question"]
        ctx = sample.get("context", "")
        ground_truth = sample["answer"]
        citation = sample["citation"]

        prompt = (
            f"<|system|>\nYou are BookMind, an academic assistant for 'Object-Oriented Modeling and Design with UML'. "
            f"Answer questions using the provided context.<|context|>\n{ctx}\n"
            f"<|user|>\n{q}\n<|assistant|>\n"
        )

        input_ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long)

        # Pretrained generation
        with torch.no_grad():
            out_pretrain = model_pretrain.generate(input_ids, max_new_tokens=30, temperature=0.5, top_k=20)
            out_sft = model_sft.generate(input_ids, max_new_tokens=30, temperature=0.5, top_k=20)

        # Slice off prompt tokens to see only newly generated assistant output
        prompt_len = input_ids.size(1)
        gen_pretrain = tokenizer.decode(out_pretrain[0, prompt_len:].tolist())
        gen_sft = tokenizer.decode(out_sft[0, prompt_len:].tolist())

        print(f"\n[Test Case {idx}]")
        print(f"Question     : {q}")
        print(f"Ground Truth : {ground_truth}")
        print(f"Citation     : {citation}")
        print(f"Pretrained Output : '{gen_pretrain.strip()}'")
        print(f"SFT Output        : '{gen_sft.strip()}'")
        print("-" * 70)


if __name__ == "__main__":
    evaluate_comparisons()
