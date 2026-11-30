"""
BookMind — Local RAG Pipeline (Phase 9 Enhanced)
Hybrid retrieval (FAISS + BM25 with RRF), cross-chapter diversification,
table/figure awareness, and grounded generation via local Qwen3 4B.
"""

import json
import os
import pickle
import re
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure huggingface offline mode to eliminate network timeout retries
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import faiss
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

from config import (
    BM25_INDEX_FILE,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_FILE,
    GENERATION_OPTIONS,
    LLM_MODEL,
    METADATA_FILE,
    RRF_K,
    TOP_K_DENSE,
    TOP_K_FINAL_COMPLEX,
    TOP_K_FINAL_DEFAULT,
    TOP_K_SPARSE,
)
from generation import (
    BaseGenerationBackend,
    CustomSLMBackend,
    QwenOllamaBackend,
    get_generation_backend,
)


def tokenize_bm25(text: str) -> List[str]:
    """Tokenize text for BM25 retrieval."""
    return re.findall(r"[a-zA-Z0-9_\-]+", text.lower())


def analyze_query_intent(query: str) -> Dict[str, Any]:
    """Analyzes user query to detect intent types (definition, comparison, process, etc.) and structural requirements."""
    q_lower = query.lower()

    # Detect comparison intent
    comparison_keywords = ["compare", "difference", "versus", " vs ", " vs.", "between", "contrast"]
    is_comparison = any(w in q_lower for w in comparison_keywords)

    # Detect definition intent
    definition_keywords = ["what is", "what are", "define", "definition of", "meaning of", "concept of"]
    is_definition = any(w in q_lower for w in definition_keywords)

    # Detect advantages / disadvantages
    adv_keywords = ["advantage", "disadvantage", "pros and cons", "benefit", "tradeoff", "drawback", "limitation"]
    is_adv_disadv = any(w in q_lower for w in adv_keywords)

    # Detect process / lifecycle intent
    process_keywords = ["process", "steps", "stages", "lifecycle", "phases", "how to", "sequence"]
    is_process = any(w in q_lower for w in process_keywords)

    # Detect example intent
    example_keywords = ["example", "sample", "instance of", "illustration"]
    is_example = any(w in q_lower for w in example_keywords)

    # Detect multi-chapter / multi-concept intent
    multi_concept_keywords = ["three models", "lifecycle", "across", "relationship between", "stages", "phases"]
    has_models_mention = sum(1 for m in ["class", "state", "interaction"] if m in q_lower) >= 2
    is_multi_chapter = any(w in q_lower for w in multi_concept_keywords) or has_models_mention

    # Detect specific table / figure numbers
    table_match = re.search(r"table\s+(\d+\.\d+)", q_lower)
    figure_match = re.search(r"(?:figure|fig\.)\s+(\d+\.\d+)", q_lower)

    target_table = f"Table {table_match.group(1)}" if table_match else None
    target_figure = f"Figure {figure_match.group(1)}" if figure_match else None

    is_table_query = "table" in q_lower
    is_figure_query = any(w in q_lower for w in ["figure", "fig.", "diagram", "diagrams", "notation", "statechart"])

    # Determine primary intent type
    if is_comparison:
        intent_type = "comparison"
    elif is_adv_disadv:
        intent_type = "advantages_disadvantages"
    elif is_process:
        intent_type = "process"
    elif is_definition:
        intent_type = "definition"
    elif is_example:
        intent_type = "example"
    elif is_figure_query or is_table_query:
        intent_type = "diagram"
    else:
        intent_type = "general"

    is_complex = is_comparison or is_multi_chapter or is_table_query or is_figure_query or (len(q_lower.split()) > 10)

    return {
        "intent_type": intent_type,
        "is_comparison": is_comparison,
        "is_definition": is_definition,
        "is_adv_disadv": is_adv_disadv,
        "is_process": is_process,
        "is_example": is_example,
        "is_multi_chapter": is_multi_chapter,
        "is_table_query": is_table_query,
        "is_figure_query": is_figure_query,
        "target_table": target_table,
        "target_figure": target_figure,
        "is_complex": is_complex,
    }


class HybridRetriever:
    """Enhanced Hybrid Retriever with RRF, Cross-Chapter Diversity, and Table/Figure Awareness."""

    def __init__(self):
        self.faiss_index: Optional[faiss.Index] = None
        self.bm25: Optional[Any] = None
        self.chunks_metadata: List[Dict[str, Any]] = []
        self.embedding_model: Optional[SentenceTransformer] = None
        self._is_loaded = False

    def load(self):
        """Loads FAISS index, BM25 model, chunks metadata, and embedding model."""
        if self._is_loaded:
            return

        if not os.path.exists(FAISS_INDEX_FILE):
            raise FileNotFoundError(
                f"FAISS index file not found at {FAISS_INDEX_FILE}. Please verify vectorstore index creation."
            )
        if not os.path.exists(BM25_INDEX_FILE):
            raise FileNotFoundError(
                f"BM25 index file not found at {BM25_INDEX_FILE}. Please verify vectorstore index creation."
            )
        if not os.path.exists(METADATA_FILE):
            raise FileNotFoundError(
                f"Metadata file not found at {METADATA_FILE}. Please verify vectorstore index creation."
            )

        self.faiss_index = faiss.read_index(str(FAISS_INDEX_FILE))

        with open(BM25_INDEX_FILE, "rb") as f:
            bm25_data = pickle.load(f)
            self.bm25 = bm25_data["bm25"]

        with open(METADATA_FILE, "r", encoding="utf-8") as f:
            self.chunks_metadata = json.load(f)

        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self._is_loaded = True

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        dense_k: int = TOP_K_DENSE,
        sparse_k: int = TOP_K_SPARSE,
        rrf_k: int = RRF_K,
    ) -> List[Dict[str, Any]]:
        """
        Executes hybrid retrieval with intent-aware boosting and cross-chapter diversification.
        """
        self.load()
        intent = analyze_query_intent(query)

        # Adaptively select top_k if not explicitly overridden
        if top_k is None:
            top_k = TOP_K_FINAL_COMPLEX if intent["is_complex"] else TOP_K_FINAL_DEFAULT

        # 1. Dense retrieval (FAISS)
        q_emb = self.embedding_model.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype=np.float32)
        dense_scores, dense_indices = self.faiss_index.search(q_emb, dense_k)

        dense_ranked = []
        for rank, (doc_idx, score) in enumerate(zip(dense_indices[0], dense_scores[0]), 1):
            if doc_idx != -1:
                dense_ranked.append((doc_idx, rank, float(score)))

        # 2. Sparse retrieval (BM25)
        q_tokens = tokenize_bm25(query)
        bm25_scores = self.bm25.get_scores(q_tokens)
        sparse_top_indices = np.argsort(bm25_scores)[::-1][:sparse_k]

        sparse_ranked = []
        for rank, doc_idx in enumerate(sparse_top_indices, 1):
            score = float(bm25_scores[doc_idx])
            sparse_ranked.append((doc_idx, rank, score))

        # 3. Reciprocal Rank Fusion with Feature Boosting
        rrf_scores: Dict[int, float] = {}
        dense_ranks_map: Dict[int, int] = {}
        sparse_ranks_map: Dict[int, int] = {}

        for doc_idx, rank, _ in dense_ranked:
            dense_ranks_map[doc_idx] = rank
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (rrf_k + rank)

        for doc_idx, rank, _ in sparse_ranked:
            sparse_ranks_map[doc_idx] = rank
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (rrf_k + rank)

        # Apply Table & Figure Targeted Boosts and Front-Matter Penalization
        for doc_idx in list(rrf_scores.keys()):
            chunk = self.chunks_metadata[doc_idx]
            text = chunk.get("text", "")
            ch = chunk.get("chapter")
            p_start = chunk.get("page_start", 0)

            # Heavily downweight front-matter (preface, TOC, index) unless explicitly queried
            if p_start < 20 or ch in (None, "General Matter", "Index"):
                rrf_scores[doc_idx] *= 0.1

            # Exact table match boost
            if intent["target_table"] and intent["target_table"] in text:
                rrf_scores[doc_idx] += 0.04
            elif intent["is_table_query"] and chunk.get("contains_table"):
                rrf_scores[doc_idx] += 0.015

            # Exact figure match boost
            if intent["target_figure"] and intent["target_figure"] in text:
                rrf_scores[doc_idx] += 0.04
            elif intent["is_figure_query"] and (chunk.get("contains_figure") or chunk.get("has_vector_drawings")):
                rrf_scores[doc_idx] += 0.015

        # 4. Cross-Chapter Diversification & Redundancy Suppression
        sorted_candidates = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)

        selected_results: List[Dict[str, Any]] = []
        selected_pages: Set[int] = set()
        chapter_counts: Dict[str, int] = {}

        for doc_idx, score in sorted_candidates:
            if len(selected_results) >= top_k:
                break

            chunk = self.chunks_metadata[doc_idx]
            ch = chunk.get("chapter") or "Unknown"
            chunk_pages = set(chunk.get("source_pages", []))

            # Redundancy check: if already covered by >75% of pages in existing results, skip unless no other options
            overlap = len(chunk_pages.intersection(selected_pages))
            if len(chunk_pages) > 0 and (overlap / len(chunk_pages)) > 0.75:
                continue

            # Diversity check for multi-chapter/comparison queries:
            # Don't let a single chapter monopolize more than 2 slots if other relevant chapters exist
            if intent["is_multi_chapter"] and chapter_counts.get(ch, 0) >= 2 and len(selected_results) < top_k - 1:
                continue

            # Accept candidate
            meta = dict(chunk)
            meta["rrf_score"] = score
            meta["dense_rank"] = dense_ranks_map.get(doc_idx)
            meta["sparse_rank"] = sparse_ranks_map.get(doc_idx)
            selected_results.append(meta)

            selected_pages.update(chunk_pages)
            chapter_counts[ch] = chapter_counts.get(ch, 0) + 1

        # Fallback: if diversification was too strict and yielded fewer than desired, backfill
        if len(selected_results) < top_k:
            existing_ids = {r["chunk_id"] for r in selected_results}
            for doc_idx, score in sorted_candidates:
                if len(selected_results) >= top_k:
                    break
                chunk = self.chunks_metadata[doc_idx]
                if chunk["chunk_id"] not in existing_ids:
                    meta = dict(chunk)
                    meta["rrf_score"] = score
                    selected_results.append(meta)
                    existing_ids.add(chunk["chunk_id"])

        return selected_results


class RAGPipeline:
    """Enhanced Local RAG Pipeline with decoupled Hybrid Retrieval and Modular Generation."""

    def __init__(self, backend: Optional[str] = None):
        self.retriever = HybridRetriever()
        self.default_backend = backend or "qwen"
        self._generators: Dict[str, BaseGenerationBackend] = {}

    def get_generator(self, backend: Optional[str] = None) -> BaseGenerationBackend:
        """Retrieves or lazily initializes the requested generation backend."""
        b_name = (backend or self.default_backend).lower().strip()
        # Normalize aliases
        if b_name in ("custom_slm", "custom", "slm", "bookmind_slm"):
            norm_key = "custom_slm"
        else:
            norm_key = "qwen"

        if norm_key not in self._generators:
            self._generators[norm_key] = get_generation_backend(norm_key)
        return self._generators[norm_key]

    @property
    def generator(self) -> BaseGenerationBackend:
        return self.get_generator(self.default_backend)

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        backend: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes hybrid retrieval, constructs the structured context, and queries the generation backend.
        """
        intent = analyze_query_intent(question)
        if top_k is None:
            top_k = TOP_K_FINAL_COMPLEX if intent["is_complex"] else TOP_K_FINAL_DEFAULT

        try:
            retrieved_chunks = self.retriever.retrieve(question, top_k=top_k)
        except Exception as e:
            return {
                "question": question,
                "answer": f"Retrieval Error: Could not load index or search textbook ({str(e)}).",
                "retrieved_chunks": [],
                "citations": [],
                "error": True,
                "backend": backend or self.default_backend,
            }

        if not retrieved_chunks:
            return {
                "question": question,
                "answer": "The answer could not be found in the provided textbook content.",
                "retrieved_chunks": [],
                "citations": [],
                "error": False,
                "backend": backend or self.default_backend,
            }

        # Build context passages with clear structural labeling
        context_blocks = []
        citations = []
        for idx, chunk in enumerate(retrieved_chunks, 1):
            chap = chunk.get("chapter") or "General Matter"
            sec = chunk.get("section") or "General Section"
            p_start = chunk.get("page_start")
            p_end = chunk.get("page_end")
            page_str = f"Page {p_start}" if p_start == p_end else f"Pages {p_start}–{p_end}"

            citation_str = f"{chap}, {sec}, {page_str}"
            if citation_str not in citations:
                citations.append(citation_str)

            context_blocks.append(
                f"[Passage {idx}] (Source: {citation_str}, Chunk ID: {chunk['chunk_id']}):\n{chunk['text']}"
            )

        context_text = "\n\n".join(context_blocks)

        active_generator = self.get_generator(backend)
        answer_text, error = active_generator.generate(
            question=question,
            context_text=context_text,
            citations=citations,
            intent=intent,
        )

        return {
            "question": question,
            "answer": answer_text,
            "retrieved_chunks": retrieved_chunks,
            "citations": citations,
            "context_text": context_text,
            "intent": intent,
            "error": error,
            "backend": backend or self.default_backend,
        }

    def generate_detailed(
        self,
        question: str,
        context_text: str,
        citations: Optional[List[str]] = None,
        backend: Optional[str] = None,
    ) -> Tuple[str, bool]:
        """Generates an in-depth, structured academic breakdown on demand."""
        active_generator = self.get_generator(backend)
        return active_generator.generate_detailed(
            question=question,
            context_text=context_text,
            citations=citations,
        )


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "What is object-oriented modeling?"
    pipeline = RAGPipeline()
    res = pipeline.query(q)
    print("Question:", res["question"])
    print("\nAnswer:\n", res["answer"])
    print("\nCitations:")
    for c in res["citations"]:
        print(f"  - {c}")
