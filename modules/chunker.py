# ============================================================
#  modules/chunker.py  –  Sentence-aware overlapping chunker
#  v3 — uses nltk.sent_tokenize so chunks never cut mid-sentence
# ============================================================
from __future__ import annotations

import re

import nltk

from config import CHUNK_SIZE, CHUNK_OVERLAP

# Download punkt tokeniser data on first use (cached after)
def _ensure_nltk():
    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


# Minimum words a chunk must have to be kept.
# Tiny tail-chunks produce poor embeddings and are usually noise.
MIN_CHUNK_WORDS = 30


def _clean_text(text: str) -> str:
    """Collapse excessive whitespace / newlines."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int  = CHUNK_SIZE,
    overlap:    int  = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split *text* into overlapping sentence-aware chunks.

    Algorithm
    ---------
    1. Tokenise into sentences with nltk.sent_tokenize.
    2. Greedily accumulate sentences until the word budget
       (chunk_size) is full → emit chunk.
    3. Back up by *overlap* words worth of sentences for
       the next chunk (true word-level overlap approximation).
    4. Drop any chunk below MIN_CHUNK_WORDS (avoids tiny
       trailing fragments that produce weak embeddings).

    Parameters
    ----------
    text       : source document text
    chunk_size : target words per chunk  (default from config)
    overlap    : words of context carried into the next chunk

    Returns
    -------
    list[str]  – non-empty list of clean text chunks
    """
    _ensure_nltk()

    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be ≥ 0 and < chunk_size")

    text      = _clean_text(text)
    sentences = nltk.sent_tokenize(text)

    if not sentences:
        raise ValueError("No sentences found after cleaning.")

    # Pre-compute word counts per sentence for speed
    sent_words: list[list[str]] = [s.split() for s in sentences]

    chunks:  list[str] = []
    start_s: int       = 0          # index of first sentence in current chunk

    while start_s < len(sentences):
        words_so_far = 0
        end_s        = start_s

        # Accumulate sentences until we hit the word budget
        while end_s < len(sentences):
            words_so_far += len(sent_words[end_s])
            end_s        += 1
            if words_so_far >= chunk_size:
                break

        chunk_text_str = " ".join(
            " ".join(sent_words[i]) for i in range(start_s, end_s)
        )

        # Only keep chunks that meet the minimum size
        if len(chunk_text_str.split()) >= MIN_CHUNK_WORDS:
            chunks.append(chunk_text_str)

        if end_s >= len(sentences):
            break

        # Walk back from end_s to find the overlap start
        # (how many sentences give us ≈ overlap words)
        overlap_words = 0
        overlap_start = end_s
        while overlap_start > start_s:
            overlap_words += len(sent_words[overlap_start - 1])
            if overlap_words >= overlap:
                break
            overlap_start -= 1

        # Advance — must always make progress to avoid infinite loop
        next_start = max(overlap_start, start_s + 1)
        start_s    = next_start

    if not chunks:
        raise ValueError(
            "Document produced no usable chunks. "
            "Try reducing MIN_CHUNK_WORDS or increasing chunk_size."
        )

    return chunks