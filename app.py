# ============================================================
#  app.py  –  Gradio UI  (v4)
#  New: model mode selector — Extractive / Generative / Both
#       Side-by-side comparison panel in "Both" mode
# ============================================================
from __future__ import annotations

import os
import sys

import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.extractor       import extract_text_from_file, extract_text_from_string
from modules.chunker         import chunk_text
from modules.embedder        import Embedder
from modules.retriever       import Retriever
from modules.reranker        import Reranker
from modules.generator       import Generator, NOT_FOUND
from modules.query_processor import correct_query
from config import (
    CHUNK_SIZE, CHUNK_OVERLAP,
    RETRIEVAL_TOP_K, FINAL_TOP_K,
    HYBRID_SCORE_THRESHOLD,
)

# ── Adaptive retry ────────────────────────────────────────────
RETRY_FACTOR    = 0.6
MAX_RETRY_STEPS = 3

# ── Lazy-load models once ─────────────────────────────────────
_embedder:  Embedder  | None = None
_retriever: Retriever | None = None
_reranker:  Reranker  | None = None
_generator: Generator | None = None


def _get_models() -> tuple[Embedder, Retriever, Reranker, Generator]:
    global _embedder, _retriever, _reranker, _generator
    if _embedder  is None: _embedder  = Embedder()
    if _retriever is None: _retriever = Retriever()
    if _reranker  is None: _reranker  = Reranker()
    if _generator is None: _generator = Generator()
    return _embedder, _retriever, _reranker, _generator


# ════════════════════════════════════════════════════════════
#  Step 1 — Index document
# ════════════════════════════════════════════════════════════

def process_document(
    file,
    pasted_text: str,
    chunk_size:  int,
    overlap:     int,
    threshold:   float,
) -> str:
    try:
        if file is not None:
            raw_text = extract_text_from_file(file.name)
            source   = os.path.basename(file.name)
        elif pasted_text.strip():
            raw_text = extract_text_from_string(pasted_text)
            source   = "pasted text"
        else:
            return "⚠️  Please upload a file **or** paste text before indexing."

        chunks = chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)

        embedder, retriever, _, _ = _get_models()
        retriever.reset()
        retriever.threshold = threshold
        embeddings = embedder.embed_chunks(chunks)
        retriever.build_index(embeddings, chunks)

        word_count = len(raw_text.split())
        return (
            f"✅  **Document indexed!**\n\n"
            f"- Source     : `{source}`\n"
            f"- Words      : {word_count:,}\n"
            f"- Chunks     : {len(chunks)}\n"
            f"- Chunk size : {chunk_size}w  (overlap: {overlap}w)\n"
            f"- Threshold  : {threshold}\n\n"
            "You can now ask questions below ↓"
        )
    except Exception as exc:
        return f"❌  **Indexing error:**\n```\n{exc}\n```"


# ════════════════════════════════════════════════════════════
#  Adaptive retrieval helper
# ════════════════════════════════════════════════════════════

def _adaptive_retrieve(retriever, q_emb, query_text, top_k):
    retriever.top_k = top_k
    threshold       = retriever.threshold
    for attempt in range(MAX_RETRY_STEPS + 1):
        candidates = retriever.retrieve(
            q_emb, query_text, threshold_override=threshold
        )
        if candidates:
            return candidates, threshold, attempt
        if attempt < MAX_RETRY_STEPS:
            threshold = round(threshold * RETRY_FACTOR, 4)
    return [], retriever.threshold, MAX_RETRY_STEPS


# ════════════════════════════════════════════════════════════
#  Step 2 — Chat QA
# ════════════════════════════════════════════════════════════

def answer_question(
    question:        str,
    chat_history:    list[dict],
    model_mode:      str,          # "Extractive", "Generative", "Both"
    retrieval_top_k: int,
    final_top_k:     int,
) -> tuple[list[dict], str, str, str]:
    """
    Returns:
      updated_chat_history,
      source_highlight_md,
      comparison_panel_md,   ← visible only in "Both" mode
      debug_md
    """
    if not question.strip():
        return chat_history, "", "", ""

    try:
        embedder, retriever, reranker, generator = _get_models()

        if not retriever.is_ready:
            msg = (
                "⚠️  No document indexed yet.  "
                "Please upload/paste a document and click **Index Document** first."
            )
            return (
                chat_history + [
                    {"role": "user",      "content": question},
                    {"role": "assistant", "content": msg},
                ],
                "", "", "",
            )

        # ── Spell correction ──────────────────────────────────
        corrected, was_corrected = correct_query(question)
        correction_note = (
            f"> 🔤 **Spell-corrected:** `{question}` → `{corrected}`\n\n"
            if was_corrected else ""
        )

        # ── Embed + adaptive retrieval ────────────────────────
        q_emb = embedder.embed_query(corrected)
        candidates, thr_used, retries = _adaptive_retrieve(
            retriever, q_emb, corrected, retrieval_top_k
        )
        retry_note = (
            f"> ♻️ **Threshold lowered** after {retries} "
            f"retr{'y' if retries==1 else 'ies'} (used `{thr_used}`)\n\n"
            if retries > 0 and candidates else ""
        )

        # ── Rerank ────────────────────────────────────────────
        reranker.final_k = final_top_k
        ranked = reranker.rerank(corrected, candidates)

        # ── Chat history for generator ────────────────────────
        past: list[tuple[str, str]] = []
        msgs = [m for m in chat_history if m.get("content")]
        for i in range(0, len(msgs) - 1, 2):
            if (msgs[i].get("role") == "user" and
                    msgs[i+1].get("role") == "assistant"):
                past.append((msgs[i]["content"], msgs[i+1]["content"]))

        # ── Map UI label → internal mode ─────────────────────
        mode_map = {
            "🔵 Extractive (RoBERTa)":        Generator.MODE_EXTRACTIVE,
            "🟠 Generative (Flan-T5)":         Generator.MODE_GENERATIVE,
            "⚡ Both (side-by-side compare)":  Generator.MODE_BOTH,
        }
        internal_mode = mode_map.get(model_mode, Generator.MODE_EXTRACTIVE)

        # ── Generate ──────────────────────────────────────────
        primary, secondary = generator.generate_answer(
            corrected, ranked, past, mode=internal_mode
        )

        # ── Format chat answer ────────────────────────────────
        formatted_answer = (
            f"{correction_note}{retry_note}"
            f"**{primary.mode}**\n\n"
            f"{primary.confidence}  **Confidence**"
            + (f"  |  Score: `{primary.extractive_score:.2f}`"
               if primary.extractive_score > 0 else "")
            + f"\n\n{primary.answer}"
        )

        # ── Comparison panel (Both mode) ──────────────────────
        comparison_md = ""
        if secondary is not None:
            comparison_md = _build_comparison(primary, secondary)

        # ── Debug panel ───────────────────────────────────────
        debug_lines = []
        if was_corrected:
            debug_lines.append(f"🔤 Query: `{question}` → `{corrected}`\n")
        if candidates:
            debug_lines.append(
                f"**Retrieval:** {len(candidates)} candidates  "
                f"(threshold: `{thr_used}`"
                f"{', retried' if retries > 0 else ''})\n"
            )
            for c in candidates:
                debug_lines.append(
                    f"- Chunk #{c.index+1}  hybrid:`{c.hybrid_score:.3f}`  "
                    f"bm25:`{c.bm25_score:.3f}`  vec:`{c.vector_score:.3f}`"
                )
            debug_lines.append(f"\n**Reranked top {len(ranked)}:**")
            for r in ranked:
                debug_lines.append(
                    f"- Chunk #{r.index+1}  "
                    f"reranker:`{r.reranker_score:.3f}`  {r.confidence}"
                )
        else:
            debug_lines.append(
                "⚠️  No candidates found.  "
                "Try rephrasing or lowering the threshold in Settings."
            )

        return (
            chat_history + [
                {"role": "user",      "content": question},
                {"role": "assistant", "content": formatted_answer},
            ],
            primary.highlighted_src,
            comparison_md,
            "\n".join(debug_lines),
        )

    except Exception as exc:
        import traceback
        err = f"❌  **Error:** `{exc}`\n```\n{traceback.format_exc()}\n```"
        return (
            chat_history + [
                {"role": "user",      "content": question},
                {"role": "assistant", "content": err},
            ],
            "", "", "",
        )


def _build_comparison(
    extractive,
    generative,
) -> str:
    """Build a side-by-side markdown comparison table."""
    ext_conf  = extractive.confidence
    gen_conf  = generative.confidence
    ext_score = (f"  |  Score: `{extractive.extractive_score:.2f}`"
                 if extractive.extractive_score > 0 else "")

    # Highlight winner
    ext_winner = "⬅️ **Winner**" if (
        extractive.answer != NOT_FOUND and generative.answer == NOT_FOUND
    ) else ""
    gen_winner = "⬅️ **Winner**" if (
        generative.answer != NOT_FOUND and extractive.answer == NOT_FOUND
    ) else ""

    return (
        "## ⚡ Side-by-Side Model Comparison\n\n"
        "| | 🔵 Extractive (RoBERTa-SQuAD2) | 🟠 Generative (Flan-T5-base) |\n"
        "|---|---|---|\n"
        f"| **Confidence** | {ext_conf}{ext_score} | {gen_conf} |\n"
        f"| **Answer** | {extractive.answer} {ext_winner} | "
        f"{generative.answer} {gen_winner} |\n"
        f"| **Mode** | Finds exact span in text | Generates from context |\n"
        f"| **Strength** | Accurate, no hallucination | Natural language, can rephrase |\n"
        f"| **Weakness** | Can't infer or summarise | May ignore context |\n"
    )


def clear_chat() -> tuple[list, str, str, str]:
    return [], "", "", ""


# ════════════════════════════════════════════════════════════
#  Gradio UI
# ════════════════════════════════════════════════════════════

CSS = """
#title    { text-align: center; }
#subtitle { text-align: center; color: #6b7280; margin-top: -8px; }
#chatbot  { min-height: 440px; }
.mode-radio label { font-weight: 600; }
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="📄 RAG Document QA v4") as demo:

        gr.Markdown("# 📄 RAG Document QA", elem_id="title")
        gr.Markdown(
            "Extractive · Generative · or compare both side-by-side. "
            "Powered by RoBERTa + Flan-T5 + FAISS + BM25 — 100% CPU.",
            elem_id="subtitle",
        )

        with gr.Row(equal_height=False):

            # ── LEFT: Document + Settings ─────────────────────
            with gr.Column(scale=4):
                gr.Markdown("## 📂 Step 1 — Load Document")

                with gr.Tab("Upload File"):
                    file_input = gr.File(
                        label="Upload PDF / DOCX / TXT",
                        file_types=[".pdf", ".docx", ".doc", ".txt"],
                        file_count="single",
                    )
                with gr.Tab("Paste Text"):
                    text_input = gr.Textbox(
                        label="Paste text here",
                        placeholder="Paste any text …",
                        lines=8,
                    )

                with gr.Accordion("⚙️  Settings", open=False):
                    chunk_size_slider = gr.Slider(
                        50, 500, step=25, value=CHUNK_SIZE,
                        label="Chunk size (words)",
                    )
                    overlap_slider = gr.Slider(
                        0, 100, step=10, value=CHUNK_OVERLAP,
                        label="Overlap (words)",
                    )
                    threshold_slider = gr.Slider(
                        0.0, 1.0, step=0.05, value=HYBRID_SCORE_THRESHOLD,
                        label="Base hybrid threshold",
                        info="Auto-lowered if nothing is found",
                    )
                    retrieval_top_k_slider = gr.Slider(
                        3, 20, step=1, value=RETRIEVAL_TOP_K,
                        label="First-pass candidates",
                    )
                    final_top_k_slider = gr.Slider(
                        1, 5, step=1, value=FINAL_TOP_K,
                        label="Final chunks to LLM",
                    )

                index_btn    = gr.Button("🗂️  Index Document", variant="primary")
                index_status = gr.Markdown("*No document indexed yet.*")

                # ── Model selector ────────────────────────────
                gr.Markdown("---")
                gr.Markdown("## 🧠 Step 2 — Choose Model")
                model_mode = gr.Radio(
                    choices=[
                        "🔵 Extractive (RoBERTa)",
                        "🟠 Generative (Flan-T5)",
                        "⚡ Both (side-by-side compare)",
                    ],
                    value="🔵 Extractive (RoBERTa)",
                    label="Answer Model",
                    elem_classes="mode-radio",
                    info=(
                        "Extractive = finds exact text span (recommended). "
                        "Generative = writes answer from context. "
                        "Both = run both and compare."
                    ),
                )

            # ── RIGHT: Chat ───────────────────────────────────
            with gr.Column(scale=6):
                gr.Markdown("## 💬 Step 3 — Ask Questions")
                gr.Markdown(
                    "<sub>💡 Typos auto-corrected · "
                    "Threshold auto-lowered if nothing found</sub>"
                )

                chatbot = gr.Chatbot(
                    elem_id="chatbot",
                    show_label=False,
                    height=440,
                    render_markdown=True,
                )

                with gr.Row():
                    question_input = gr.Textbox(
                        placeholder="Ask anything — typos are fine! …",
                        show_label=False,
                        scale=9,
                        container=False,
                    )
                    ask_btn   = gr.Button("Send",      variant="primary", scale=1)
                    clear_btn = gr.Button("🗑️ Clear",                    scale=1)

        # ── Comparison panel (shown in Both mode) ─────────────
        with gr.Row():
            comparison_output = gr.Markdown(
                value="",
                visible=True,
                label="Model Comparison",
            )

        # ── Sources + Debug ───────────────────────────────────
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📌 Answer Sources")
                source_output = gr.Markdown(
                    value="*Sources appear here after asking.*"
                )
            with gr.Column():
                with gr.Accordion("🔬 Retrieval Debug", open=False):
                    debug_output = gr.Markdown(value="*No retrieval yet.*")

        # ── Examples ─────────────────────────────────────────
        gr.Markdown("---")
        gr.Markdown("### 💡 Example Questions")
        gr.Examples(
            examples=[
                ["What is machine learning?"],
                ["What is regression?"],
                ["What is clustering?"],
                ["What is a support vector machine?"],
                ["What metodology was used?"],        # typo on purpose
                ["Explane reinforcement learning."],  # typo on purpose
            ],
            inputs=question_input,
        )

        gr.Markdown(
            "---\n<center><sub>"
            "Gradio · FAISS · BM25 (stemmed) · SentenceTransformers · "
            "CrossEncoder · RoBERTa-SQuAD2 · Flan-T5-base · pyspellchecker · nltk — CPU-only"
            "</sub></center>"
        )

        # ── Event wiring ─────────────────────────────────────
        ask_inputs  = [question_input, chatbot, model_mode,
                       retrieval_top_k_slider, final_top_k_slider]
        ask_outputs = [chatbot, source_output,
                       comparison_output, debug_output]

        def _ask_and_clear(q, hist, mode, rk, fk):
            res = answer_question(q, hist, mode, rk, fk)
            return res[0], res[1], res[2], res[3], ""

        index_btn.click(
            fn=process_document,
            inputs=[file_input, text_input,
                    chunk_size_slider, overlap_slider, threshold_slider],
            outputs=index_status,
        )
        ask_btn.click(
            fn=_ask_and_clear,
            inputs=ask_inputs,
            outputs=[chatbot, source_output,
                     comparison_output, debug_output, question_input],
        )
        question_input.submit(
            fn=_ask_and_clear,
            inputs=ask_inputs,
            outputs=[chatbot, source_output,
                     comparison_output, debug_output, question_input],
        )
        clear_btn.click(
            fn=clear_chat,
            outputs=[chatbot, source_output, comparison_output, debug_output],
        )

    return demo


# ════════════════════════════════════════════════════════════
#  Entry point
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  RAG Document QA  v4 — starting …")
    print("  Models load lazily on first use.")
    print("=" * 60)

    ui = build_ui()
    ui.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        css=CSS,
    )