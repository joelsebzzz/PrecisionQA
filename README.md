# 📄 RAG Document QA — Setup & Usage Guide

A fully local, CPU-only Retrieval-Augmented Generation system for
answering questions over PDF, DOCX, TXT, or pasted text.

---

## 🗂️ Project Structure

```
rag_qa/
├── app.py              ← Gradio UI  (run this)
├── config.py           ← All tuneable constants
├── requirements.txt    ← Python dependencies
└── modules/
    ├── extractor.py    ← File → plain text
    ├── chunker.py      ← Split text into chunks
    ├── embedder.py     ← Sentence-Transformer embeddings
    ├── retriever.py    ← FAISS index + similarity search
    └── generator.py    ← Flan-T5-base answer generation
```

---

## ⚙️ Setup in PyCharm

### 1 — Create a virtual environment (recommended)

```bash
# Inside the rag_qa/ folder
python -m venv venv
```

Activate it:
- **Windows** : `venv\Scripts\activate`
- **macOS/Linux** : `source venv/bin/activate`

### 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> **CPU-only PyTorch note**  
> If you want to save ~1 GB of disk space by skipping CUDA support:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

### 3 — Run the app

```bash
python app.py
```

The browser will open automatically at **http://127.0.0.1:7860**

> First run will download ~500 MB of model weights (cached locally
> after that).

---

## 🚀 How to Use

1. **Load Document** — Upload a PDF/DOCX/TXT file, or paste text directly.
2. **Index Document** — Click the blue button to extract, chunk, embed,
   and build the FAISS index.
3. **Ask a Question** — Type any question and click **Get Answer**
   (or press Enter).

---

## ⚙️ Settings (expandable panel)

| Setting | Default | Effect |
|---|---|---|
| Chunk size | 500 words | Larger = more context per chunk |
| Chunk overlap | 50 words | More overlap = less chance of cutting a sentence at a boundary |
| Similarity threshold | 1.0 | Lower = stricter; raise if getting "Not found" too often |
| Top-K chunks | 3 | How many chunks to feed the LLM |

---

## 🔧 Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Re-activate venv and re-run `pip install -r requirements.txt` |
| Slow first answer | Models are loading from disk — subsequent answers are faster |
| "Not found in document" | Raise the similarity threshold slider |
| PDF shows no text | PDF may be scanned/image-based; use OCR tools first |
| Out of memory | Switch to `flan-t5-small` in `config.py` |
