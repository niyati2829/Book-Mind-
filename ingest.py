"""
BookMind — Textbook Ingestion & Vectorstore Pipeline
Extracts text from 'Object-Oriented Modeling and Design with UML' (2nd Ed.),
segments into structural chunks, and builds FAISS and BM25 hybrid indices.
"""

import json
import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List

import faiss
import fitz  # PyMuPDF
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import (
    BM25_INDEX_FILE,
    CHUNKS_FILE,
    DATA_DIR,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_FILE,
    METADATA_FILE,
    VECTORSTORE_DIR,
)

PDF_PATH = DATA_DIR / "books" / "ooad book.pdf"
EXTRACTED_PAGES_FILE = DATA_DIR / "extracted_pages.jsonl"


def extract_pages(pdf_path: Path) -> List[Dict[str, Any]]:
    """Extracts text and metadata page by page from the textbook PDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Textbook PDF not found at {pdf_path}")

    doc = fitz.open(str(pdf_path))
    pages = []
    print(f"[*] Extracting {len(doc)} pages from {pdf_path.name}...")

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()
        pages.append({
            "page_number": page_num + 1,
            "text": text,
            "char_count": len(text),
        })

    return pages


def build_vectorstore(chunks: List[Dict[str, Any]], embedding_model_name: str = EMBEDDING_MODEL_NAME):
    """Encodes chunks with sentence-transformers and saves FAISS and BM25 indices."""
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    texts = [c["text"] for c in chunks]

    print(f"[*] Encoding {len(texts)} chunks with {embedding_model_name}...")
    model = SentenceTransformer(embedding_model_name)
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    # 1. Build & Save FAISS Index (Cosine similarity via Inner Product on normalized vectors)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(FAISS_INDEX_FILE))
    print(f"[+] FAISS index saved to: {FAISS_INDEX_FILE} ({index.ntotal} vectors)")

    # Save raw embeddings
    np.save(str(VECTORSTORE_DIR / "embeddings.npy"), embeddings)

    # 2. Build & Save BM25 Index
    print("[*] Building BM25 index...")
    tokenized_corpus = [re.findall(r"\b\w+\b", t.lower()) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(BM25_INDEX_FILE, "wb") as f:
        pickle.dump({"bm25": bm25}, f)
    print(f"[+] BM25 index saved to: {BM25_INDEX_FILE}")

    # 3. Save Chunk Metadata
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)
    print(f"[+] Chunks metadata saved to: {METADATA_FILE}")


def main():
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    # If chunks.jsonl already exists, use it to build/refresh indices
    if CHUNKS_FILE.exists():
        print(f"[*] Loading existing chunks from {CHUNKS_FILE}...")
        chunks = []
        with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))
        print(f"[+] Loaded {len(chunks)} chunks.")
        build_vectorstore(chunks)
    else:
        print(f"[*] Chunks file not found. Extracting PDF...")
        pages = extract_pages(PDF_PATH)
        with open(EXTRACTED_PAGES_FILE, "w", encoding="utf-8") as f:
            for p in pages:
                f.write(json.dumps(p) + "\n")
        print(f"[+] Saved {len(pages)} extracted pages to {EXTRACTED_PAGES_FILE}.")


if __name__ == "__main__":
    main()
