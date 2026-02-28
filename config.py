# ============================================================
#  config.py  –  Central configuration for the RAG QA system
#  v2 — BM25 hybrid, cross-encoder reranking, confidence labels
# ============================================================

# ── Chunking ─────────────────────────────────────────────────
# Smaller chunks = sharper embeddings = better retrieval
CHUNK_SIZE    = 200   # words per chunk  (was 500)
CHUNK_OVERLAP = 30    # words of overlap (was 50)

# ── Embedding model ──────────────────────────────────────────
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ── Hybrid retrieval weights  (must sum to 1.0) ───────────────
BM25_WEIGHT   = 0.30   # keyword match
VECTOR_WEIGHT = 0.70   # semantic similarity

# ── Retrieval ────────────────────────────────────────────────
RETRIEVAL_TOP_K        = 10    # candidates fetched (before reranking)
FINAL_TOP_K            = 3     # chunks kept after reranking → to LLM
HYBRID_SCORE_THRESHOLD = 0.20  # 0-1; discard below this before reranking

# ── Cross-encoder reranker ────────────────────────────────────
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── Confidence thresholds  (cross-encoder raw logit score) ────
# Calibrated for ms-marco-MiniLM-L-6-v2
CONFIDENCE_HIGH   =  4.0   # logit ≥  4  → 🟢 High
CONFIDENCE_MEDIUM = -1.0   # logit ≥ -1  → 🟡 Medium  (else 🔴 Low)

# ── Generator ────────────────────────────────────────────────
GENERATOR_MODEL_NAME = "google/flan-t5-base"
MAX_NEW_TOKENS       = 256

# ── Chat history ─────────────────────────────────────────────
MAX_HISTORY_TURNS = 4   # past Q&A pairs passed as context to LLM