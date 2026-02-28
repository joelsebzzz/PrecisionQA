# ============================================================
#  modules/extractor.py  –  Extract plain text from any source
# ============================================================
from __future__ import annotations

import os
import pathlib
import re


# ── Q&A format cleaner ────────────────────────────────────────
# Many student/exam PDFs look like:
#   "1. What is SVM? Ans: A Support Vector Machine is …"
# RoBERTa is trained on plain prose (Wikipedia), so it struggles
# when the context itself looks like a Q&A sheet.
# This cleaner converts those chunks into plain prose by:
#   1. Removing "Ans:" / "Answer:" prefixes  (keep the answer text)
#   2. Removing the embedded question lines  (keep only the answers)
#   3. Stripping leading question numbers    ("23. " → "")

_ANS_PREFIX = re.compile(r"\bAns(?:wer)?\s*:\s*", re.IGNORECASE)

_QUESTION_LINE = re.compile(
    r"(?m)^\s*(?:\d+[\.\)]\s*)?(?:Q(?:uestion)?\s*[\.\):]?\s*)?"
    r"(?:What|How|Why|When|Where|Who|Which|Define|Explain|Describe|"
    r"List|State|Differentiate|Compare|Discuss)\b[^\n]*\n?",
    re.IGNORECASE,
)

_NUMBERED_PREFIX = re.compile(r"(?m)^\s*\d+[\.\)]\s+")


def _clean_qa_format(text: str) -> str:
    """
    Strip Q&A scaffolding so only answer prose remains.

    1. Replace "Ans:" with a newline — answer text becomes its own sentence.
    2. Remove lines that are pure questions.
    3. Remove leading numbering ("23. " → "").
    4. Collapse excess blank lines.
    """
    text = _ANS_PREFIX.sub("\n", text)
    text = _QUESTION_LINE.sub("", text)
    text = _NUMBERED_PREFIX.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


# ── PDF ──────────────────────────────────────────────────────
def _extract_pdf(file_path: str) -> str:
    try:
        import pdfplumber
    except ImportError as e:
        raise ImportError("pdfplumber is required for PDF support.  "
                          "Run: pip install pdfplumber") from e

    text_parts: list[str] = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

    if not text_parts:
        raise ValueError("No readable text found in PDF.  "
                         "The file may be scanned/image-based.")
    return "\n".join(text_parts)


# ── DOCX ─────────────────────────────────────────────────────
def _extract_docx(file_path: str) -> str:
    try:
        import docx
    except ImportError as e:
        raise ImportError("python-docx is required for DOCX support.  "
                          "Run: pip install python-docx") from e

    doc = docx.Document(file_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    if not paragraphs:
        raise ValueError("No readable text found in DOCX file.")
    return "\n".join(paragraphs)


# ── TXT ──────────────────────────────────────────────────────
def _extract_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read().strip()
    if not text:
        raise ValueError("The TXT file appears to be empty.")
    return text


# ── Public API ───────────────────────────────────────────────
def extract_text_from_file(file_path: str) -> str:
    """
    Detect file type by extension and extract clean text.

    Parameters
    ----------
    file_path : str
        Absolute or relative path to the uploaded file.

    Returns
    -------
    str
        Cleaned plain text extracted from the file.
    """
    ext = pathlib.Path(file_path).suffix.lower()

    extractors = {
        ".pdf":  _extract_pdf,
        ".docx": _extract_docx,
        ".doc":  _extract_docx,
        ".txt":  _extract_txt,
    }

    if ext not in extractors:
        raise ValueError(
            f"Unsupported file type '{ext}'.  "
            "Supported: PDF, DOCX, DOC, TXT."
        )

    raw = extractors[ext](file_path)
    return _clean_qa_format(raw)


def extract_text_from_string(raw_text: str) -> str:
    """
    Validate and return pasted / typed text as-is.

    Parameters
    ----------
    raw_text : str
        Direct text provided by the user.

    Returns
    -------
    str
        Stripped plain text.
    """
    text = raw_text.strip()
    if not text:
        raise ValueError("No text was provided.")
    return _clean_qa_format(text)