"""
BookMind — Configuration Module
Local environment configuration and RAG pipeline hyperparameters.
"""

import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
CHUNKS_FILE = DATA_DIR / "chunks.jsonl"
FAISS_INDEX_FILE = VECTORSTORE_DIR / "index.faiss"
BM25_INDEX_FILE = VECTORSTORE_DIR / "bm25.pkl"
METADATA_FILE = VECTORSTORE_DIR / "chunks_metadata.json"

# Models
LLM_MODEL = "qwen3:4b"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# RAG & Generation Parameters
TOP_K_DENSE = 12
TOP_K_SPARSE = 12
TOP_K_FINAL_DEFAULT = 3
TOP_K_FINAL_COMPLEX = 4
TOP_K_FINAL = TOP_K_FINAL_DEFAULT
RRF_K = 60

# Generation settings optimized for fast, concise responses on Apple Silicon M2
# num_predict=500 accommodates Qwen3 internal reasoning buffer and returns a crisp 50-120 word response
GENERATION_OPTIONS = {
    "temperature": 0.1,
    "num_ctx": 2048,
    "num_predict": 500,
    "top_p": 0.9,
    "keep_alive": "1h",
}

# Detailed on-demand explanation options (expanded token budget)
DETAILED_GENERATION_OPTIONS = {
    "temperature": 0.1,
    "num_ctx": 2500,
    "num_predict": 800,
    "top_p": 0.9,
    "keep_alive": "1h",
}

# Generation Backend Configuration
# Active default: "qwen" (via local Ollama)
# Alternative experimental backend: "custom_slm" (custom BookMind Transformer v2)
GENERATION_BACKEND = "qwen"

# Custom SLM Configuration for independently trained BookMindTransformer v2
CUSTOM_SLM_CONFIG = {
    "model_name": "BookMind-SLM v2",
    "architecture": "BookMindTransformer",
    "tokenizer_dir": BASE_DIR / "models" / "tokenizer",
    "tokenizer_path": BASE_DIR / "models" / "tokenizer" / "tokenizer.json",
    "pretrained_checkpoint": BASE_DIR / "models" / "checkpoints" / "bookmind_pretrain_best.pt",
    "finetuned_checkpoint": BASE_DIR / "models" / "checkpoints" / "bookmind_sft_v2_best.pt",
    "checkpoint_path": BASE_DIR / "models" / "checkpoints" / "bookmind_sft_v2_best.pt",
    "device": "mps" if os.uname().sysname == "Darwin" else "cpu",
    "max_seq_len": 256,
    "max_new_tokens": 56,
    "temperature": 0.3,
    "top_k": 20,
    "repetition_penalty": 1.2,
}

# Environment configurations for PyTorch/FAISS Apple Silicon stability
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
