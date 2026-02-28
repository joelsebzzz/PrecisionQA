# ============================================================
#  modules/query_processor.py  –  Query spell-correction  (NEW)
#  v3 — fixes typos before embedding & BM25 search
# ============================================================
from __future__ import annotations

import re
import string

import nltk
from nltk.stem import PorterStemmer
from spellchecker import SpellChecker

# ── One-time setup ───────────────────────────────────────────
_stemmer    = PorterStemmer()
_spellcheck = SpellChecker()


# ── Stop-words to skip during spell-check ────────────────────
# We don't want to "correct" domain terms, abbreviations, or
# proper nouns that pyspellchecker doesn't know about.
_STOP_WORDS: set[str] = {
    "i", "me", "my", "we", "our", "you", "your", "he", "she",
    "they", "their", "it", "its", "what", "which", "who", "whom",
    "this", "that", "these", "those", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "shall", "should", "may", "might",
    "can", "could", "not", "and", "but", "or", "if", "in", "on",
    "at", "to", "for", "of", "with", "by", "from", "up", "about",
    "the", "a", "an",
}


def _looks_like_domain_term(word: str) -> bool:
    """
    Heuristic: skip spell-check for tokens that look like
    abbreviations, acronyms, numbers, or mixed-case proper nouns.
    """
    # All-caps abbreviation (e.g. NLP, AI, ML, RL)
    if word.isupper() and len(word) <= 6:
        return True
    # Contains digits  (e.g. GPT-4, T5, 2024)
    if any(ch.isdigit() for ch in word):
        return True
    # CamelCase proper noun  (e.g. PyTorch, WordNet)
    if word[0].isupper() and any(c.islower() for c in word[1:]):
        return True
    return False


def correct_query(query: str) -> tuple[str, bool]:
    """
    Spell-correct a user query word-by-word.

    Skips correction for:
      - stop-words
      - domain/acronym heuristics
      - words already in the spell-checker dictionary

    Parameters
    ----------
    query : str  – raw user question

    Returns
    -------
    (corrected_query, was_corrected)
      corrected_query : str  – cleaned query (may be unchanged)
      was_corrected   : bool – True if at least one word was fixed
    """
    tokens         = query.split()
    corrected_tokens = []
    was_corrected  = False

    for token in tokens:
        # Strip punctuation for checking, but preserve it for output
        bare = token.strip(string.punctuation).lower()
        punct_suffix = token[len(bare.rstrip(string.punctuation)):]  # trailing punct

        if (
            not bare
            or bare in _STOP_WORDS
            or _looks_like_domain_term(token)
        ):
            corrected_tokens.append(token)
            continue

        # pyspellchecker: unknown() returns set of misspelled words
        if _spellcheck.unknown([bare]):
            suggestion = _spellcheck.correction(bare)
            if suggestion and suggestion != bare:
                # Preserve original capitalisation style
                if token[0].isupper():
                    suggestion = suggestion.capitalize()
                corrected_tokens.append(suggestion)
                was_corrected = True
                continue

        corrected_tokens.append(token)

    return " ".join(corrected_tokens), was_corrected


def stem_tokens(text: str) -> list[str]:
    """
    Tokenise *text* and stem each token with Porter Stemmer.

    Used by the BM25 index so that "learning", "learned",
    and "learns" all map to the same stem "learn".

    Parameters
    ----------
    text : str  – a chunk or query string

    Returns
    -------
    list[str]  – stemmed, lowercase tokens  (punctuation stripped)
    """
    raw_tokens = re.findall(r"[a-zA-Z']+", text.lower())
    return [_stemmer.stem(t) for t in raw_tokens if t]
