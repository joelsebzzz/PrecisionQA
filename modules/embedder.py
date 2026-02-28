# ============================================================
#  modules/embedder.py  –  Sentence-Transformer embeddings
# ============================================================
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBED_MODEL_NAME


class Embedder:
    """
    Thin wrapper around SentenceTransformer for CPU-only use.

    The model is loaded once and reused for every encode call,
    so instantiate this class once and pass it around.
    """

    def __init__(self, model_name: str = EMBED_MODEL_NAME) -> None:
        print(f"[Embedder] Loading model '{model_name}' …")
        self.model = SentenceTransformer(model_name, device="cpu")
        print("[Embedder] Model ready.")

    # ── Public helpers ────────────────────────────────────────

    def embed_chunks(self, chunks: list[str]) -> np.ndarray:
        """
        Embed a list of text chunks.

        Returns
        -------
        np.ndarray  shape (n_chunks, embedding_dim),  dtype float32
        """
        if not chunks:
            raise ValueError("Cannot embed an empty list of chunks.")

        embeddings = self.model.encode(
            chunks,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,   # unit vectors → L2 ≡ cosine
        )
        return embeddings.astype("float32")

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string.

        Returns
        -------
        np.ndarray  shape (1, embedding_dim),  dtype float32
        """
        if not query.strip():
            raise ValueError("Query must not be empty.")

        embedding = self.model.encode(
            [query],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embedding.astype("float32")
