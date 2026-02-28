# ============================================================
#  modules/retriever.py  –  Hybrid BM25 + FAISS retrieval
#  v3 — BM25 uses Porter-stemmed tokens for robustness
# ============================================================
from __future__ import annotations

from dataclasses import dataclass, field

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from config import (
    BM25_WEIGHT,
    VECTOR_WEIGHT,
    RETRIEVAL_TOP_K,
    HYBRID_SCORE_THRESHOLD,
)
from modules.query_processor import stem_tokens


@dataclass
class CandidateChunk:
    """A chunk with its hybrid retrieval score and sub-scores."""
    text:         str
    index:        int
    hybrid_score: float
    bm25_score:   float = 0.0
    vector_score: float = 0.0


class Retriever:
    """
    Two-stage hybrid retriever with stemmed BM25.

    Stage 1a — BM25Okapi    : stemmed keyword match
    Stage 1b — FAISS L2     : semantic similarity
    Stage 2  — Weighted sum : normalised hybrid score [0, 1]

    Stemming means "Reinforcement", "reinforce", "reinforced"
    all match the same BM25 token → far more robust to query
    variation and minor spelling differences.
    """

    def __init__(
        self,
        top_k:     int   = RETRIEVAL_TOP_K,
        threshold: float = HYBRID_SCORE_THRESHOLD,
    ) -> None:
        self.top_k     = top_k
        self.threshold = threshold

        self._chunks:    list[str]                = []
        self._bm25:      BM25Okapi | None         = None
        self._index:     faiss.IndexFlatL2 | None = None

    # ── Build ─────────────────────────────────────────────────

    def build_index(
        self,
        embeddings: np.ndarray,
        chunks: list[str],
    ) -> None:
        """
        Build stemmed BM25 index + FAISS index from *chunks*.

        Parameters
        ----------
        embeddings : np.ndarray  shape (n, dim)  float32
        chunks     : list[str]
        """
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be 2-D (n_chunks, dim).")
        if len(embeddings) != len(chunks):
            raise ValueError("embeddings and chunks must have equal length.")

        self._chunks = list(chunks)

        # ── Stemmed BM25 ──────────────────────────────────────
        # Each chunk is tokenised into stemmed tokens so BM25
        # matches on word roots, not exact surface forms.
        stemmed_corpus = [stem_tokens(c) for c in chunks]
        self._bm25     = BM25Okapi(stemmed_corpus)

        # ── FAISS ─────────────────────────────────────────────
        dim         = embeddings.shape[1]
        self._index = faiss.IndexFlatL2(dim)
        self._index.add(embeddings)   # type: ignore[arg-type]

        print(
            f"[Retriever] Index built — {len(chunks)} chunks, "
            f"dim={dim}  (stemmed BM25 + FAISS hybrid)"
        )

    # ── Query ────────────────────────────────────────────────

    def retrieve(
        self,
        query_embedding: np.ndarray,
        query_text:      str,
        threshold_override: float | None = None,
    ) -> list[CandidateChunk]:
        """
        Hybrid search returning chunks above the score threshold.

        Parameters
        ----------
        query_embedding    : np.ndarray  shape (1, dim)
        query_text         : str  – spell-corrected query for BM25
        threshold_override : float | None
            If given, use this instead of self.threshold.
            Used by the adaptive retry in app.py.

        Returns
        -------
        list[CandidateChunk]  sorted by hybrid_score descending.
        """
        if self._index is None or self._bm25 is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        n = len(self._chunks)
        if n == 0:
            return []

        effective_threshold = (
            threshold_override
            if threshold_override is not None
            else self.threshold
        )

        # ── Stemmed BM25 ──────────────────────────────────────
        stemmed_query = stem_tokens(query_text)
        raw_bm25      = self._bm25.get_scores(stemmed_query)
        bm25_norm     = self._safe_normalise(raw_bm25)

        # ── FAISS ─────────────────────────────────────────────
        k                  = min(n, self.top_k * 2)
        distances, indices = self._index.search(query_embedding, k)
        vector_scores      = np.zeros(n, dtype=np.float32)
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1:
                vector_scores[idx] = float(max(0.0, 1.0 - dist / 2.0))

        # ── Hybrid combination ────────────────────────────────
        hybrid      = BM25_WEIGHT * bm25_norm + VECTOR_WEIGHT * vector_scores
        top_indices = np.argsort(hybrid)[::-1][: self.top_k]

        results: list[CandidateChunk] = []
        for idx in top_indices:
            score = float(hybrid[idx])
            if score < effective_threshold:
                continue
            results.append(
                CandidateChunk(
                    text=self._chunks[idx],
                    index=int(idx),
                    hybrid_score=score,
                    bm25_score=float(bm25_norm[idx]),
                    vector_score=float(vector_scores[idx]),
                )
            )

        return results

    # ── Utilities ────────────────────────────────────────────

    def reset(self) -> None:
        self._index  = None
        self._bm25   = None
        self._chunks = []
        print("[Retriever] Index cleared.")

    @property
    def is_ready(self) -> bool:
        return self._index is not None and len(self._chunks) > 0

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @staticmethod
    def _safe_normalise(arr: np.ndarray) -> np.ndarray:
        lo, hi = arr.min(), arr.max()
        if hi - lo < 1e-9:
            return np.zeros_like(arr, dtype=np.float32)
        return ((arr - lo) / (hi - lo)).astype(np.float32)