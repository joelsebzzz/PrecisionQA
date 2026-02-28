# ============================================================
#  modules/generator.py  –  Dual-mode answer generation
#  v4 — Mode A: Flan-T5-base (generative)
#       Mode B: roberta-base-squad2 (extractive)
#  Both share the same input/output contract so the UI can
#  swap between them and display results side-by-side.
# ============================================================
from __future__ import annotations

from dataclasses import dataclass, field

from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    pipeline,
)

from config import GENERATOR_MODEL_NAME, MAX_NEW_TOKENS, MAX_HISTORY_TURNS
from modules.reranker import RankedChunk

NOT_FOUND = "Not found in document."

# Model identifier for the extractive QA model
EXTRACTIVE_MODEL_NAME = "deepset/roberta-base-squad2"

# Concatenated context character limit fed to RoBERTa.
# roberta-base has a 512-token limit; ~1800 chars ≈ safe upper bound.
EXTRACTIVE_MAX_CONTEXT_CHARS = 1800


# ── Shared answer dataclass ───────────────────────────────────
@dataclass
class GeneratedAnswer:
    answer:         str
    confidence:     str            # e.g. "🟢 High"
    confidence_raw: str            # e.g. "High"
    source_chunks:  list[RankedChunk]
    highlighted_src: str
    mode:           str = ""       # "Generative (Flan-T5)" | "Extractive (RoBERTa)"
    extractive_score: float = 0.0  # confidence score from roberta (0-1)


# ════════════════════════════════════════════════════════════
#  Mode A — Generative  (Flan-T5-base)
# ════════════════════════════════════════════════════════════

class GenerativeGenerator:
    """
    Flan-T5-base: generates an answer from a prompt.
    Good for summaries and rephrasing.
    Weak at strict extraction — sometimes ignores context.
    """

    MODE_LABEL = "Generative (Flan-T5-base)"

    def __init__(self, model_name: str = GENERATOR_MODEL_NAME) -> None:
        print(f"[Generative] Loading '{model_name}' …")
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model     = T5ForConditionalGeneration.from_pretrained(model_name)
        self.model.eval()
        print("[Generative] Ready.")

    def generate(
        self,
        question:      str,
        ranked_chunks: list[RankedChunk],
        history:       list[tuple[str, str]],
    ) -> GeneratedAnswer:

        if not ranked_chunks:
            return self._not_found(ranked_chunks)

        context      = self._build_context(ranked_chunks)
        history_text = self._build_history(history)
        prompt       = self._build_prompt(question, context, history_text)

        inputs = self.tokenizer(
            prompt, return_tensors="pt",
            truncation=True, max_length=1024,
        )
        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
        answer = self.tokenizer.decode(
            out_ids[0], skip_special_tokens=True
        ).strip() or NOT_FOUND

        best       = ranked_chunks[0]
        confidence = best.confidence
        conf_raw   = best.confidence_raw
        if answer == NOT_FOUND:
            confidence, conf_raw = "🔴 Low", "Low"

        return GeneratedAnswer(
            answer=answer,
            confidence=confidence,
            confidence_raw=conf_raw,
            source_chunks=ranked_chunks,
            highlighted_src=_build_source_highlight(ranked_chunks, answer),
            mode=self.MODE_LABEL,
        )

    # ── helpers ──────────────────────────────────────────────

    def _not_found(self, chunks: list[RankedChunk]) -> GeneratedAnswer:
        return GeneratedAnswer(
            answer=NOT_FOUND,
            confidence="🔴 Low", confidence_raw="Low",
            source_chunks=chunks, highlighted_src="",
            mode=self.MODE_LABEL,
        )

    @staticmethod
    def _build_context(chunks: list[RankedChunk]) -> str:
        return "\n\n---\n\n".join(
            f"[Source {i+1}]\n{c.text}" for i, c in enumerate(chunks)
        )

    @staticmethod
    def _build_history(history: list[tuple[str, str]]) -> str:
        if not history:
            return ""
        lines = ["Previous conversation:"]
        for q, a in history[-MAX_HISTORY_TURNS:]:
            lines += [f"Q: {q}", f"A: {a}"]
        return "\n".join(lines)

    @staticmethod
    def _build_prompt(question: str, context: str, history: str) -> str:
        hist_block = f"{history}\n\n" if history else ""
        return (
            "You are a precise question-answering assistant. "
            "Answer using ONLY the information in the sources. "
            f'If the answer is absent, say exactly: "{NOT_FOUND}"\n\n'
            f"{hist_block}"
            f"Sources:\n{context}\n\n"
            f"Question: {question}\n\nAnswer:"
        )


# ════════════════════════════════════════════════════════════
#  Mode B — Extractive  (RoBERTa-base SQuAD2)
# ════════════════════════════════════════════════════════════

class ExtractiveGenerator:
    """
    deepset/roberta-base-squad2: finds the exact answer span.

    Runs over a single concatenated context built from all ranked
    chunks (up to EXTRACTIVE_MAX_CONTEXT_CHARS). This gives RoBERTa
    the widest possible search window in one pass, which is more
    accurate than per-chunk scoring.

    SQuAD2 training means it returns an empty string with a very low
    score when it cannot find an answer — we use MIN_SCORE to catch
    that instead of hallucinating.
    """

    MODE_LABEL = "Extractive (RoBERTa-SQuAD2)"

    # Fix 1 — lowered from 0.10 to 0.01 so we never silently
    # discard a correct answer just because the score is low.
    # The confidence *label* (🟢/🟡/🔴) communicates certainty to the user.
    MIN_SCORE = 0.01

    def __init__(self, model_name: str = EXTRACTIVE_MODEL_NAME) -> None:
        print(f"[Extractive] Loading '{model_name}' …")
        self._pipe = pipeline(
            "question-answering",
            model=model_name,
            tokenizer=model_name,
            device=-1,          # CPU
        )
        print("[Extractive] Ready.")

    def generate(
        self,
        question:      str,
        ranked_chunks: list[RankedChunk],
        history:       list[tuple[str, str]],   # unused — extractive is stateless
    ) -> GeneratedAnswer:

        if not ranked_chunks:
            return self._not_found(ranked_chunks)

        # Fix 2 — concatenate all top chunks into one context.
        # RoBERTa trained on prose paragraphs; giving it one clean
        # block of text works much better than isolated chunks.
        combined_context = self._build_context(ranked_chunks)

        try:
            result = self._pipe(
                question=question,
                context=combined_context,
                max_answer_len=200,
                handle_impossible_answer=True,
            )
            best_score  = result["score"]
            best_answer = result["answer"].strip()
        except Exception:
            return self._not_found(ranked_chunks)

        if best_score < self.MIN_SCORE or not best_answer:
            return self._not_found(ranked_chunks)

        # Map extractive score → confidence label
        confidence, conf_raw = self._score_to_confidence(best_score)

        return GeneratedAnswer(
            answer=best_answer,
            confidence=confidence,
            confidence_raw=conf_raw,
            source_chunks=ranked_chunks,
            highlighted_src=_build_source_highlight(
                ranked_chunks, best_answer
            ),
            mode=self.MODE_LABEL,
            extractive_score=best_score,
        )

    # ── helpers ──────────────────────────────────────────────

    def _not_found(self, chunks: list[RankedChunk]) -> GeneratedAnswer:
        return GeneratedAnswer(
            answer=NOT_FOUND,
            confidence="🔴 Low", confidence_raw="Low",
            source_chunks=chunks, highlighted_src="",
            mode=self.MODE_LABEL,
        )

    @staticmethod
    def _build_context(chunks: list[RankedChunk]) -> str:
        """
        Concatenate ranked chunks into one prose block for RoBERTa.
        Truncate to EXTRACTIVE_MAX_CONTEXT_CHARS to stay within the
        512-token limit of roberta-base.
        """
        parts = [c.text.strip() for c in chunks if c.text.strip()]
        combined = " ".join(parts)
        return combined[:EXTRACTIVE_MAX_CONTEXT_CHARS]

    @staticmethod
    def _score_to_confidence(score: float) -> tuple[str, str]:
        # Fix 4 — recalibrated thresholds.
        # Old: 0.65=High, 0.30=Medium → missed most real answers.
        # New: 0.30=High, 0.10=Medium → matches real RoBERTa score range.
        if score >= 0.30:
            return "🟢 High",   "High"
        elif score >= 0.10:
            return "🟡 Medium", "Medium"
        else:
            return "🔴 Low",    "Low"


# ════════════════════════════════════════════════════════════
#  Unified Generator  (facade — used by app.py)
# ════════════════════════════════════════════════════════════

class Generator:
    """
    Thin facade that owns both sub-generators and delegates
    based on the *mode* argument passed at call time.

    Modes
    -----
    "generative"  → Flan-T5-base
    "extractive"  → RoBERTa-SQuAD2
    "both"        → run both, return the extractive answer but
                    include both results for side-by-side display
    """

    MODE_GENERATIVE = "generative"
    MODE_EXTRACTIVE = "extractive"
    MODE_BOTH       = "both"

    def __init__(self) -> None:
        self._generative: GenerativeGenerator | None = None
        self._extractive: ExtractiveGenerator | None = None

    # ── Lazy loaders ─────────────────────────────────────────

    def _get_generative(self) -> GenerativeGenerator:
        if self._generative is None:
            self._generative = GenerativeGenerator()
        return self._generative

    def _get_extractive(self) -> ExtractiveGenerator:
        if self._extractive is None:
            self._extractive = ExtractiveGenerator()
        return self._extractive

    # ── Public API ───────────────────────────────────────────

    def generate_answer(
        self,
        question:      str,
        ranked_chunks: list[RankedChunk],
        history:       list[tuple[str, str]],
        mode:          str = MODE_EXTRACTIVE,
    ) -> tuple[GeneratedAnswer, GeneratedAnswer | None]:
        """
        Generate answer(s) based on *mode*.

        Returns
        -------
        (primary_answer, secondary_answer | None)

        In "both" mode, primary = extractive, secondary = generative.
        In single-model modes, secondary is None.
        """
        if mode == self.MODE_GENERATIVE:
            return self._get_generative().generate(
                question, ranked_chunks, history
            ), None

        elif mode == self.MODE_EXTRACTIVE:
            return self._get_extractive().generate(
                question, ranked_chunks, history
            ), None

        elif mode == self.MODE_BOTH:
            ext = self._get_extractive().generate(
                question, ranked_chunks, history
            )
            gen = self._get_generative().generate(
                question, ranked_chunks, history
            )
            return ext, gen

        else:
            raise ValueError(f"Unknown mode '{mode}'. "
                             "Use 'generative', 'extractive', or 'both'.")


# ════════════════════════════════════════════════════════════
#  Shared helper (used by both sub-generators)
# ════════════════════════════════════════════════════════════

def _build_source_highlight(
    chunks:  list[RankedChunk],
    answer:  str,
) -> str:
    if not chunks or answer == NOT_FOUND:
        return ""
    lines = []
    for i, chunk in enumerate(chunks, 1):
        # Highlight the answer span inside the chunk text if found
        display_text = chunk.text[:400].strip()
        if answer and answer != NOT_FOUND:
            display_text = display_text.replace(
                answer, f"**{answer}**", 1
            )
        lines.append(
            f"**Source {i}** — chunk #{chunk.index + 1}  "
            f"| Relevance: {chunk.confidence}  "
            f"| Reranker: `{chunk.reranker_score:.2f}`\n"
            f"> {display_text}"
            f"{'…' if len(chunk.text) > 400 else ''}"
        )
    return "\n\n".join(lines)