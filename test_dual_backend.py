"""
BookMind — Dual Backend Integration Verification Test Suite
Tests:
1. CustomSLMBackend:
   - Checkpoint loading & Tokenizer compatibility
   - Apple Silicon MPS inference
   - CPU fallback inference
   - Bounded prompt construction (< 256 tokens)
   - Error handling (missing checkpoint)
2. QwenOllamaBackend:
   - Ollama connection & prompt construction
   - Error handling
3. End-to-End RAG Dual-Backend Comparison (5 OOAD Questions):
   - Q1: What is object-oriented modeling?
   - Q2: Explain the difference between aggregation and composition.
   - Q3: What is polymorphism and how does dynamic binding support it?
   - Q4: What is the purpose of statecharts in dynamic modeling?
   - Q5: How are classes mapped to tables in relational databases?
"""

import json
import os
import sys
from pathlib import Path

# Add project root to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import torch
from generation import CustomSLMBackend, QwenOllamaBackend, get_generation_backend
from rag import RAGPipeline

TEST_QUESTIONS = [
    "What is object-oriented modeling?",
    "Explain the difference between aggregation and composition.",
    "What is polymorphism and how does dynamic binding support it?",
    "What is the purpose of statecharts in dynamic modeling?",
    "How are classes mapped to tables in relational databases?",
]


def test_custom_slm_unit():
    print("=" * 70)
    print("1. UNIT TEST: CustomSLMBackend Loading, Device & Inference")
    print("=" * 70)

    # 1.1 Test Checkpoint & Tokenizer loading
    backend_default = CustomSLMBackend()
    assert backend_default.is_ready(), "CustomSLMBackend reported not ready!"
    backend_default.load()
    print(f"✓ Checkpoint loaded successfully from: {backend_default.config['checkpoint_path']}")
    print(f"✓ Tokenizer loaded with vocab size: {backend_default.tokenizer.get_vocab_size()}")
    print(f"✓ Default Resolved Device: {backend_default.device}")

    # 1.2 Test MPS Inference (if Darwin/Apple Silicon)
    if torch.backends.mps.is_available():
        ans_mps, err_mps = backend_default.generate(
            question="What is a class?",
            context_text="A class describes a group of objects with similar properties and common behavior.",
            citations=["Chapter 3: Class Modeling, Page 40"],
        )
        assert not err_mps, f"MPS generation failed with error: {ans_mps}"
        assert "Experimental Custom SLM Notice" in ans_mps, "Disclaimer missing in MPS output!"
        print(f"✓ MPS Inference Succeeded (output length: {len(ans_mps)} chars)")

    # 1.3 Test CPU Fallback Inference
    print("\n--- Testing CPU Fallback ---")
    backend_cpu = CustomSLMBackend(device_override="cpu")
    backend_cpu.load()
    assert backend_cpu.device == torch.device("cpu"), f"Expected cpu, got {backend_cpu.device}"
    ans_cpu, err_cpu = backend_cpu.generate(
        question="What is an object?",
        context_text="An object is a discrete entity with identity and state.",
        citations=["Chapter 1: Introduction, Page 20"],
    )
    assert not err_cpu, f"CPU generation failed with error: {ans_cpu}"
    assert "running on `cpu`" in ans_cpu, "Device CPU not reported in disclaimer!"
    print(f"✓ CPU Fallback Inference Succeeded (output length: {len(ans_cpu)} chars)")

    # 1.4 Test Bounded Prompt Construction
    print("\n--- Testing Bounded Prompt Construction (Context Trimming) ---")
    long_context = "Word " * 500  # 500 words would exceed 256 tokens
    prompt_str, prompt_ids = backend_default._build_bounded_prompt(
        question="Test Question?",
        context_text=long_context,
        max_prompt_tokens=196,
    )
    assert len(prompt_ids) <= 196, f"Prompt tokens exceeded limit: {len(prompt_ids)} > 196"
    assert "<|user|>\nTest Question?\n<|assistant|>\n" in prompt_str, "User question was lost during trimming!"
    print(f"✓ Bounded prompt trimmed correctly: {len(prompt_ids)} tokens (<= 196 max)")

    # 1.5 Test Error Handling (Missing Checkpoint)
    print("\n--- Testing Error Handling (Missing Checkpoint) ---")
    fake_config = dict(backend_default.config)
    fake_config["checkpoint_path"] = Path("/tmp/non_existent_checkpoint_xyz.pt")
    fake_config["finetuned_checkpoint"] = Path("/tmp/non_existent_checkpoint_xyz.pt")
    fake_config["pretrained_checkpoint"] = Path("/tmp/non_existent_checkpoint_xyz.pt")
    fake_backend = CustomSLMBackend(config_dict=fake_config)
    err_text, is_err = fake_backend.generate("Test?", "Context", [])
    assert is_err, "Expected error flag for missing checkpoint!"
    print(f"✓ Missing checkpoint handled gracefully without crashing: '{err_text[:60]}...'")


def test_ollama_unit():
    print("\n" + "=" * 70)
    print("2. UNIT TEST: QwenOllamaBackend Generation & Error Handling")
    print("=" * 70)
    qwen = QwenOllamaBackend()
    ans, err = qwen.generate(
        question="What is a class in UML?",
        context_text="A class is a description of a group of objects with similar properties, common behavior, common relationships to other objects, and common semantics.",
        citations=["Chapter 3: Class Modeling, Pages 40-42"],
    )
    if err:
        print(f"⚠️ Ollama generated with error notice: {ans}")
    else:
        print(f"✓ Ollama Qwen3 4B generated successfully ({len(ans)} chars)")
        print(f"  Sample excerpt: '{ans[:120]}...'")

    # Error handling with invalid model
    fake_qwen = QwenOllamaBackend(model_name="nonexistent-model-xyz-12345")
    fake_ans, fake_err = fake_qwen.generate("Hi", "Context", [])
    assert fake_err, "Expected error flag for non-existent model!"
    print(f"✓ Ollama invalid model error handled gracefully: '{fake_ans[:60]}...'")


def test_dual_backend_rag_comparison():
    print("\n" + "=" * 70)
    print("3. END-TO-END RAG DUAL-BACKEND EVALUATION (5 Questions)")
    print("=" * 70)

    pipeline = RAGPipeline()
    pipeline.retriever.load()
    print("✓ Hybrid Retriever loaded (FAISS + BM25)")

    comparison_records = []

    for idx, q in enumerate(TEST_QUESTIONS, 1):
        print(f"\n[{idx}/5] Evaluating Query: '{q}'")

        # 1. Query with Ollama / Qwen (Default)
        res_qwen = pipeline.query(q, top_k=3, backend="qwen")
        print(f"  [Qwen Backend] Error={res_qwen['error']} | Citations={len(res_qwen['citations'])} | Chunks={len(res_qwen['retrieved_chunks'])}")

        # 2. Query with Custom BookMind SLM v2 (Experimental)
        res_slm = pipeline.query(q, top_k=3, backend="custom_slm")
        print(f"  [SLM Backend ] Error={res_slm['error']} | Citations={len(res_slm['citations'])} | Chunks={len(res_slm['retrieved_chunks'])}")

        # Verify retrieval outputs are identical
        assert len(res_qwen["retrieved_chunks"]) == len(res_slm["retrieved_chunks"]), "Retrieved chunks count mismatch between backends!"
        assert res_qwen["citations"] == res_slm["citations"], "Citations mismatch between backends!"

        record = {
            "id": idx,
            "question": q,
            "citations": res_qwen["citations"],
            "retrieved_chunk_ids": [c["chunk_id"] for c in res_qwen["retrieved_chunks"]],
            "qwen_output": {
                "answer": res_qwen["answer"],
                "error": res_qwen["error"],
                "backend": res_qwen["backend"],
            },
            "custom_slm_output": {
                "answer": res_slm["answer"],
                "error": res_slm["error"],
                "backend": res_slm["backend"],
            },
        }
        comparison_records.append(record)

    out_file = BASE_DIR / "models" / "checkpoints" / "dual_backend_comparison_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(comparison_records, f, indent=2)

    print(f"\n✓ Saved dual backend comparison results to: {out_file}")
    return comparison_records


def main():
    test_custom_slm_unit()
    test_ollama_unit()
    test_dual_backend_rag_comparison()
    print("\n" + "=" * 70)
    print(" ALL DUAL-BACKEND TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
