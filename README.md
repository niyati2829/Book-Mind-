# 📚 BookMind — Offline AI Textbook Companion & Custom SLM

> **An end-to-end, privacy-preserving, 100% local Question-Answering system and Small Language Model (SLM) for academic textbook comprehension.**  
> Grounded strictly in ***Object-Oriented Modeling and Design with UML* (2nd Edition)** by Michael Blaha and James Rumbaugh (501 pages).

---

## 📑 Table of Contents
- [1. Executive Summary](#1-executive-summary)
- [2. Problem Statement](#2-problem-statement)
- [3. Project Objectives](#3-project-objectives)
- [4. Key Features](#4-key-features)
- [5. System Architecture & Workflow](#5-system-architecture--workflow)
- [6. Hybrid Retrieval Engine](#6-hybrid-retrieval-engine)
- [7. Custom BookMind SLM Architecture](#7-custom-bookmind-slm-architecture)
- [8. SLM Training Pipeline](#8-slm-training-pipeline)
- [9. Dual-Backend Generation Engine](#9-dual-backend-generation-engine)
- [10. Technology Stack](#10-technology-stack)
- [11. Repository Structure](#11-repository-structure)
- [12. Installation & Environment Setup](#12-installation--environment-setup)
- [13. Running the Application](#13-running-the-application)
- [14. Selecting the Generation Backend](#14-selecting-the-generation-backend)
- [15. Training & Fine-Tuning Instructions](#15-training--fine-tuning-instructions)
- [16. Model Checkpoint & Tokenizer Specifications](#16-model-checkpoint--tokenizer-specifications)
- [17. Current Limitations](#17-current-limitations)
- [18. Future Improvements](#18-future-improvements)

---

## 1. Executive Summary

**BookMind** is a fully offline, local AI textbook companion that enables students and software engineering professionals to interactively query and study complex academic literature. Developed and benchmarked on consumer-grade hardware (Apple Silicon M2, 8 GB Unified Memory), BookMind delivers fast, grounded synthesis without reliance on external cloud APIs, internet connectivity, or paid inference services.

The system features a **Modular Dual-Backend**:
1. **Ollama Qwen3 4B (Verified Default):** Provides comprehensive, textbook-grounded answers with precise chapter, section, and page citations.
2. **BookMind-SLM v2 (Custom Local Model):** A purpose-built, 3.22-million parameter causal Transformer trained entirely from scratch on the textbook corpus, demonstrating custom tokenizer creation, autoregressive pretraining, and instruction fine-tuning on resource-constrained devices.

---

## 2. Problem Statement

Modern Large Language Models (LLMs) present several critical barriers in educational and enterprise contexts:
1. **Cloud Dependency & Privacy:** Student queries, textbook copyrighted materials, and proprietary notes are transmitted across third-party cloud servers.
2. **Hallucination & Lack of Academic Grounding:** General-purpose LLMs frequently blend competing methodologies, inventing UML conventions or misattributing design patterns.
3. **High Resource Demands:** Standard LLMs (7B–70B parameters) require dedicated cloud GPUs or heavyweight workstations, making them inaccessible for lightweight student laptops.
4. **Shallow Retrieval:** Standard naive dense RAG systems struggle with nuanced academic textbooks where technical terms (e.g., *"association"*, *"aggregation"*, *"multiplicity"*) appear across hundreds of pages.

---

## 3. Project Objectives

- **100% Offline & Private:** Zero network requests during inference; runs entirely in local memory on macOS Metal (`mps`) or CPU.
- **Strict Evidence Grounding:** Eliminate hallucinations by binding generation directly to retrieved textbook passages and surfacing exact source citations.
- **Dual-Retrieval Synergy:** Combine dense semantic embeddings (`BAAI/bge-small-en-v1.5`) with sparse lexical matching (`BM25Okapi`) via Reciprocal Rank Fusion (RRF).
- **Independent SLM Development:** Build, tokenize, pretrain, and fine-tune a custom Small Language Model from scratch using PyTorch on Apple Silicon MPS without pretrained weights.
- **Academic UI/UX:** Provide a streamlined Streamlit interface featuring concise summaries, expandable detailed breakdowns, and verified source passage inspection.

---

## 4. Key Features

- **Hybrid RRF Search:** Blends vector similarity search and keyword matching to handle both semantic conceptual questions and exact technical keyword queries.
- **Front-Matter & Index Filtering:** Heuristically down-weights preface, table of contents, and index fragments to prioritize instructional chapters.
- **Two-Tier Answer Presentation:**
  - *Primary View:* Crisp, concise summary (50–120 words) for rapid review.
  - *On-Demand View:* Collapsed expandable academic breakdown detailing theoretical principles, implementation mechanisms, and concrete textbook examples.
- **Interactive Source Attribution:** Formatted source pills indicating Chapter, Section, and exact Page ranges.
- **Dual Engine Toggle:** Seamless real-time switching between Ollama Qwen3 4B and the custom BookMind-SLM v2 via the sidebar.

---

## 5. System Architecture & Workflow

```text
       +-------------------------------------------------------------+
       |             501-Page Textbook PDF ("ooad book.pdf")         |
       +-------------------------------------------------------------+
                                      |
                            [PyMuPDF / ingest.py]
                                      v
       +-------------------------------------------------------------+
       |            377 Semantic Structural Textbook Chunks          |
       +-------------------------------------------------------------+
               |                                             |
     [Dense Embedding: BGE-Small]                 [Sparse Tokenizer: BM25]
               v                                             v
     +-------------------+                         +-------------------+
     | FAISS Index (IP)  |                         |  BM25 Index (pkl) |
     +-------------------+                         +-------------------+
               \                                             /
                \--->  [Reciprocal Rank Fusion (k=60)]  <---/
                                      |
                        [Top-k Filtered Passages]
                                      |
                     +---------------------------------+
                     |    Generation Backend Switcher  |
                     +---------------------------------+
                            /                     \
                           v                       v
               +----------------------+  +----------------------+
               |   Ollama Qwen3 4B    |  |   BookMind-SLM v2    |
               | (Verified Synthesis) |  | (Custom 3.22M Model) |
               +----------------------+  +----------------------+
                           \                       /
                            v                     v
       +-------------------------------------------------------------+
       |     Streamlit Interface (Grounded Answer + Citations)       |
       +-------------------------------------------------------------+
```

---

## 6. Hybrid Retrieval Engine

BookMind implements a multi-stage hybrid retrieval strategy:

1. **Dense Semantic Retrieval:**
   - Model: `BAAI/bge-small-en-v1.5` (384-dimensional normalized vectors).
   - Index: FAISS `IndexFlatIP` (Exact Inner Product / Cosine Similarity).
   - Candidate pool: Top-12 passages.
2. **Sparse Lexical Retrieval:**
   - Algorithm: `BM25Okapi` with lowercase word-boundary tokenization.
   - Candidate pool: Top-12 passages.
3. **Reciprocal Rank Fusion (RRF):**
   $$RRF\_Score(d) = \sum_{m \in \{dense, sparse\}} \frac{1}{k + rank_m(d)} \quad (k = 60)$$
4. **Heuristic Context Filtering:**
   - Down-weights front-matter chunks (Pages 1–19, Table of Contents, and indices) by $0.1\times$ to prevent instructional pollution.
   - Applies targeted score boosts ($+0.04$) for explicit table and figure inquiries.
   - Applies cross-chapter diversity filtering to prevent a single chapter from dominating comparison queries.

---

## 7. Custom BookMind SLM Architecture

The custom language model (`BookMindTransformer`) is an autoregressive decoder-only Transformer implemented in pure PyTorch (`models/slm_model.py`):

| Parameter / Hyperparameter | Specification |
| :--- | :--- |
| **Model Type** | Causal Autoregressive Decoder Transformer |
| **Total Parameters** | **3,219,968** (~3.22 Million) |
| **Layers ($N$)** | 4 Transformer Blocks |
| **Attention Heads ($H$)** | 4 Heads (Head Dimension: 64) |
| **Embedding Dimension ($d_{model}$)** | 256 |
| **Feed-Forward Dimension ($d_{ff}$)** | 768 ($3 \times d_{model}$) |
| **Maximum Sequence Length** | 256 tokens |
| **Vocabulary Size** | 2,048 BPE tokens |
| **Weight Tying** | Input token embeddings tied to final LM projection head |
| **Normalization** | Pre-LayerNorm (`nn.LayerNorm`, $\epsilon = 1e-5$) |
| **Hardware Target** | Apple Silicon Metal (`mps`) with automatic CPU fallback |

---

## 8. SLM Training Pipeline

The custom SLM was developed and trained entirely on a MacBook Air M2 (8 GB RAM):

```text
Textbook Pages (501)
       │
       ▼
[train_tokenizer.py] ──> Custom 2048-token BPE Tokenizer (vocab.json)
       │
       ▼
[dataset_pretrain.py] ──> 1,291 Pretraining Sequences of Length 256
       │
       ▼
[train_pretrain.py]  ──> 10 Epochs Causal Pretraining (bookmind_pretrain_best.pt)
       │
       ▼
[dataset_sft_v2.py]  ──> 180 Multi-Turn OOAD QA Instruction Examples
       │
       ▼
[train_sft_v2.py]    ──> Supervised Fine-Tuning with Assistant Loss Masking
       │
       ▼
Production SLM: bookmind_sft_v2_best.pt (Validation Loss: 2.8469)
```

1. **Tokenizer Training (`train_tokenizer.py`):** Trains a HuggingFace BPE tokenizer with 2,048 tokens and 5 special tokens: `<|pad|>`, `<|user|>`, `<|assistant|>`, `<|eos|>`, `<|context|>`.
2. **Causal Pretraining (`train_pretrain.py`):** Trains from scratch for 10 epochs using AdamW ($\eta = 5 \times 10^{-4}$ with cosine decay, gradient clipping 1.0). Initial validation loss decreased from $6.12 \to 4.74$.
3. **Instruction Dataset Creation (`dataset_sft_v2.py`):** Curates 180 multi-chapter QA pairs covering classes, inheritance, polymorphism, state modeling, and sequence diagrams.
4. **Supervised Fine-Tuning (`train_sft_v2.py`):** Fine-tunes with strict **assistant-only loss masking** (user prompts receive label `-100`). Validation loss converged to $2.8469$.

---

## 9. Dual-Backend Generation Engine

| Dimension | Ollama Qwen3 4B | Custom BookMind-SLM v2 |
| :--- | :--- | :--- |
| **Primary Role** | Production academic companion | Experimental embedded SLM |
| **Model Size** | 4.0 Billion parameters | 3.22 Million parameters |
| **Inference Engine** | Local Ollama Daemon (`/api/chat`) | Direct PyTorch MPS tensor pipeline |
| **Generation Speed** | ~25 tokens/sec (~18–25s per response) | ~80 tokens/sec (~2.5s per response) |
| **Context Window** | 2,048 tokens | 256 tokens (tightly bounded prompt) |
| **Grounding Mechanism**| Strict prompt constraints + citations | Context prefix conditioning |

---

## 10. Technology Stack

- **Core Runtime:** Python 3.12
- **Deep Learning Framework:** PyTorch 2.2+ (Metal Performance Shaders acceleration)
- **Tokenization:** Hugging Face `tokenizers`
- **Vector Search:** `faiss-cpu` (1.16.0)
- **Keyword Search:** `rank-bm25` (0.2.2)
- **Embeddings:** `sentence-transformers` (`BAAI/bge-small-en-v1.5`)
- **Document Ingestion:** PyMuPDF (`fitz`)
- **Local LLM Server:** Ollama (`qwen3:4b`)
- **Web Interface:** Streamlit (1.67.0) with custom Dark Academic UI theme

---

## 11. Repository Structure

```text
BookMind/
├── .streamlit/
│   └── config.toml                  # Native dark mode and server configuration
├── data/
│   ├── books/
│   │   └── ooad book.pdf            # Source textbook (501 pages)
│   ├── vectorstore/
│   │   ├── bm25.pkl                 # Pickled BM25 model
│   │   ├── chunks_metadata.json     # Segmented chunk metadata and page maps
│   │   ├── embeddings.npy           # Precomputed 384-d normalized embeddings
│   │   └── index.faiss              # FAISS Inner Product vector index
│   ├── chunks.jsonl                 # 377 extracted structural text chunks
│   ├── extracted_pages.jsonl        # 501 page-by-page textbook text extracts
│   ├── pretrain_dataset.pt          # Tokenized causal pretraining tensor dataset
│   ├── sft_dataset_v2.pt            # Tokenized instruction dataset with loss masks
│   └── sft_samples_v2.json          # 180 curated textbook Q&A instruction pairs
├── models/
│   ├── checkpoints/
│   │   ├── bookmind_pretrain_best.pt    # Pretrained base Transformer checkpoint
│   │   ├── bookmind_sft_v2_best.pt      # Production fine-tuned SLM checkpoint
│   │   ├── pretrain_history.json        # Pretraining loss logs and metrics
│   │   ├── quality_audit_results.json   # 20-prompt qualitative audit records
│   │   ├── sft_v2_evaluation_results.json # Quantitative test benchmarks
│   │   └── sft_v2_history.json          # Fine-tuning epoch loss logs
│   ├── tokenizer/
│   │   ├── special_tokens.json      # Special token mapping
│   │   ├── tokenizer.json           # HuggingFace BPE merges and configuration
│   │   └── vocab.json               # 2,048 vocabulary mapping
│   ├── dataset_pretrain.py          # Pretraining tokenization script
│   ├── dataset_sft_v2.py            # Instruction dataset generation script
│   ├── evaluate_sft_v2.py           # Multi-checkpoint evaluation suite
│   ├── slm_model.py                 # BookMindTransformer PyTorch architecture
│   ├── train_pretrain.py            # Causal pretraining training loop
│   ├── train_sft_v2.py              # Supervised fine-tuning training loop
│   └── train_tokenizer.py           # Custom BPE tokenizer training script
├── app.py                           # Streamlit Web Application
├── config.py                        # System configuration & generation options
├── generation.py                    # Modular Dual-Backend Engine (Qwen & SLM)
├── ingest.py                        # PDF ingestion & index builder
├── rag.py                           # Hybrid RRF retriever and RAG pipeline
├── requirements.txt                 # Project dependencies
├── slm_model.py                     # Root compatibility proxy for unpickling
└── test_dual_backend.py             # Integration test suite for both backends
```

---

## 12. Installation & Environment Setup

### Prerequisites
- macOS (Apple Silicon recommended for MPS acceleration) or Linux/Windows
- Python 3.10+ (Python 3.12 recommended)
- [Ollama](https://ollama.ai) installed and running locally

### Step 1: Clone the Repository
```bash
git clone https://github.com/niyati2829/Book-Mind-.git
cd Book-Mind-
```

### Step 2: Create a Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure Local Ollama
In a separate terminal window, start Ollama and pull the verified `qwen3:4b` model:
```bash
ollama serve
ollama pull qwen3:4b
```

---

## 13. Running the Application

Ensure your virtual environment is active and Ollama is running:

```bash
# Launch Streamlit with offline mode enabled
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 14. Selecting the Generation Backend

Inside the Streamlit sidebar:
1. **Ollama Qwen3 4B (Verified):**
   - Recommended for thorough academic study, detailed concept comparisons, and coursework.
   - Generates structured, citation-backed answers in 15–25 seconds.
2. **BookMind Custom SLM (Experimental):**
   - Demonstrates local inference on the 3.22M parameter `BookMindTransformer`.
   - Runs directly on Apple Silicon MPS in ~2.5 seconds with low memory overhead (<100 MB RAM).

---

## 15. Training & Fine-Tuning Instructions

If you wish to retrain or modify the custom SLM from scratch:

```bash
# 1. Train the custom BPE tokenizer
python models/train_tokenizer.py

# 2. Prepare the causal pretraining dataset
python models/dataset_pretrain.py

# 3. Pretrain BookMindTransformer on Apple MPS
python models/train_pretrain.py

# 4. Generate the instruction fine-tuning dataset
python models/dataset_sft_v2.py

# 5. Execute supervised fine-tuning
python models/train_sft_v2.py

# 6. Evaluate checkpoints
python models/evaluate_sft_v2.py
```

---

## 16. Model Checkpoint & Tokenizer Specifications

- **Production Checkpoint:** `models/checkpoints/bookmind_sft_v2_best.pt` (12.3 MB)
- **Base Pretrained Checkpoint:** `models/checkpoints/bookmind_pretrain_best.pt` (12.3 MB)
- **Tokenizer Files:** Located in `models/tokenizer/` (`tokenizer.json`, `vocab.json`, `special_tokens.json`)

*All model weights are self-contained within this repository and do not require external cloud downloads or Git LFS setup.*

---

## 17. Current Limitations

1. **Context Window Constraint (SLM):** The custom 3.22M SLM is limited to 256 tokens sequence length due to 8 GB unified memory training budgets, requiring compact prompts.
2. **Grammatical Artifacts (SLM):** Due to its lightweight 3.22M parameter size and training on a single textbook corpus, the SLM occasionally exhibits lexical repetition or incomplete sentences compared to 4B+ models.
3. **Complex Diagram Parsing:** Vector diagrams and nested UML interaction sequence charts in the PDF are represented through extracted textual descriptions and structural captions rather than raw visual pixels.

---

## 18. Future Improvements

- **Rotary Position Embeddings (RoPE):** Upgrade from absolute learnable positional embeddings to RoPE to support dynamic sequence extension.
- **Multimodal UML Support:** Integrate a local lightweight vision-encoder (e.g., MobileCLIP) to directly parse complex UML sequence and deployment diagrams.
- **Direct Preference Optimization (DPO):** Align the custom SLM against negative/unsupported answer samples to further suppress hallucinations.
- **Quantization (GGUF / Int4):** Quantize the custom SLM into 4-bit integer weights for execution on microcontrollers and embedded mobile devices.

---

## 📄 License & Academic Attribution
Developed as an academic AI research project for *Object-Oriented Modeling and Design with UML*.  
Designed & Implemented by **Niyati Jha** ([@niyati2829](https://github.com/niyati2829)).
