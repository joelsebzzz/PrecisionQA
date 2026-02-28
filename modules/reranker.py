# ============================================================
#  modules/reranker.py  –  Cross-encoder reranking  (NEW)
#  v2 — scores (question, chunk) pairs for precise relevance
# ============================================================
from __future__ import annotations

from dataclasses import dataclass

from sentence_transformers import CrossEncoder

from config import (
    RERANKER_MODEL_NAME,
    FINAL_TOP_K,
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
)
from modules.retriever import CandidateChunk


@dataclass
class RankedChunk:
    """A reranked chunk with confidence metadata."""
    text:             str
    index:            int
    hybrid_score:     float    # from first-pass retrieval
    reranker_score:   float    # raw cross-encoder logit
    confidence:       str      # "🟢 High" | "🟡 Medium" | "🔴 Low"
    confidence_raw:   str      # e.g. "High"  (for programmatic use)


class Reranker:
    """
    Cross-encoder reranker using ms-marco-MiniLM-L-6-v2.

    Takes the first-pass retrieval candidates and re-scores each
    (question, chunk) pair — much more accurate than vector distance
    alone because the model reads both texts jointly.
    """

    def __init__(self, model_name: str = RERANKER_MODEL_NAME) -> None:
        print(f"[Reranker] Loading cross-encoder '{model_name}' …")
        self.model    = CrossEncoder(model_name, device="cpu")
        self.final_k  = FINAL_TOP_K
        print("[Reranker] Cross-encoder ready.")

    # ── Public API ───────────────────────────────────────────

    def rerank(
        self,
        question:   str,
        candidates: list[CandidateChunk],
    ) -> list[RankedChunk]:
        """
        Rerank *candidates* for *question* and return the top-K.

        Parameters
        ----------
        question   : str                  – the user's question
        candidates : list[CandidateChunk] – first-pass results

        Returns
        -------
        list[RankedChunk]
            Top ``FINAL_TOP_K`` chunks sorted by reranker_score desc.
            Empty if candidates is empty.
        """
        if not candidates:
            return []

        # Build (question, chunk_text) pairs for the cross-encoder
        pairs  = [(question, c.text) for c in candidates]
        scores = self.model.predict(pairs)          # list[float]

        ranked: list[RankedChunk] = []
        for chunk, score in zip(candidates, scores):
            score_f    = float(score)
            conf_label, conf_raw = self._confidence(score_f)
            ranked.append(
                RankedChunk(
                    text=chunk.text,
                    index=chunk.index,
                    hybrid_score=chunk.hybrid_score,
                    reranker_score=score_f,
                    confidence=conf_label,
                    confidence_raw=conf_raw,
                )
            )

        # Sort by cross-encoder score, best first
        ranked.sort(key=lambda x: x.reranker_score, reverse=True)
        return ranked[: self.final_k]

    # ── Private ───────────────────────────────────────────────

    @staticmethod
    def _confidence(score: float) -> tuple[str, str]:
        """Map a raw logit score to a human-readable confidence label."""
        if score >= CONFIDENCE_HIGH:
            return "🟢 High", "High"
        elif score >= CONFIDENCE_MEDIUM:
            return "🟡 Medium", "Medium"
        else:
            return "🔴 Low", "Low"
