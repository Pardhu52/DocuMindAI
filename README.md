# DocuMind AI

**PDF-Based Retrieval-Augmented Generation (RAG) Question Answering System with Evaluation Dashboard**

> **Windows-Compatible Pure-Python BM25 Edition:** This version replaces native PyTorch, Sentence Transformers, and FAISS binaries with a pure-Python **BM25 (`rank-bm25`)** lexical retrieval engine so the entire app runs cleanly on **Windows 11 (Python 3.11)** with **Smart App Control enabled** — no WSL, Ubuntu, or disabled security required.

---

## Table of Contents

- [Why BM25 for Local Windows Testing?](#why-bm25-for-local-windows-testing)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Architecture & Workflow](#architecture--workflow)
- [Evaluation Metrics (Lexical vs. Embedding-Based)](#evaluation-metrics-lexical-vs-embedding-based)
- [Project Structure](#project-structure)
- [Windows Local Setup (`D:\Projects\DocuMindAI`)](#windows-local-setup-dprojectsdocumindai)
- [Environment Variables](#environment-variables)
- [Running & Testing Locally](#running--testing-locally)
- [Evaluation Workflow](#evaluation-workflow)
- [Later Cloud Deployment (Streamlit Community Cloud / Linux)](#later-cloud-deployment-streamlit-community-cloud--linux)
- [Security & Privacy](#security--privacy)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Interview Walkthrough Guide](#interview-walkthrough-guide)

---

## Why BM25 for Local Windows Testing?

On Windows machines with **Smart App Control (SAC)** enabled, unsigned native DLLs bundled inside `torch`, `sentence-transformers`, and `faiss-cpu` are often blocked from loading.

Instead of weakening Windows security or installing WSL, this edition uses:

- **`rank-bm25` (`BM25Okapi`)** — a single pure-Python file (`rank_bm25.py`) with zero compiled binaries or DLLs.
- **Lucene non-negative IDF smoothing** — `IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))` so scores stay strictly `>= 0` even on 1–2 chunk PDFs, and chunks with zero matched query terms always score `0.0`.
- **Full end-to-end RAG testing** — PyMuPDF extraction, recursive chunking, SHA-256 deduplication, multi-PDF filtering, Groq LLM grounded generation with page citations, Context Explorer, and the Evaluation Dashboard all work identically.

---

## Features

- **Multi-PDF Upload & Validation:** Validates `.pdf` extensions, file sizes (50 MB max), `%PDF-` headers, empty/corrupted files, password-protected PDFs, and SHA-256 content-hash deduplication.
- **Scanned PDF Detection:** Flags PDFs with little or no extractable text and warns when OCR is required.
- **Configurable Recursive Chunking:** Adjust `chunk_size` (default `1000`) and `chunk_overlap` (default `200`) in the sidebar and rebuild the BM25 index without re-uploading files.
- **Pure-Python BM25 Lexical Retrieval:** Lowercase alphanumeric tokenization preserving numbers and acronyms (e.g., `gpt`, `4o`, `q4`, `2026`), stopword removal with short-query fallback, and deterministic tie-breaking.
- **Exact Document Filtering:** Builds a scoped subset `BM25Okapi` index over only the selected PDF(s), keeping IDF weights and top-K ranking strictly accurate.
- **Incremental Indexing & Management:** Add new PDFs without losing existing documents, delete individual PDFs, or clear everything with confirmation.
- **Grounded Chat Assistant (Groq):** Strict grounding system prompt, `temperature=0.0`, inline `[Document Name, p. X]` citations, expandable context cards showing **matched query terms**, token usage, and latency breakdowns.
- **Retrieved Context Explorer:** Debug BM25 rankings independently of the LLM with query token previews, interactive Plotly BM25 score bar charts, and threshold pass/fail badges.
- **Real Evaluation Dashboard:** Upload CSV datasets, download templates, edit questions inline, compute deterministic IR metrics, run Groq Custom LLM-as-Judge estimates, compare configurations across runs, and export results to CSV.

---

## Technology Stack

| Layer | Local Windows BM25 Edition | Later Linux / Cloud Semantic Upgrade |
| --- | --- | --- |
| Frontend / UI | Streamlit | Streamlit |
| PDF Extraction | PyMuPDF (`pymupdf`) | PyMuPDF (`pymupdf`) |
| Text Chunking | LangChain Text Splitters | LangChain Text Splitters |
| Retrieval Engine | **`rank-bm25` (`BM25Okapi`, pure Python)** | `sentence-transformers` (`all-MiniLM-L6-v2`) + `faiss-cpu` (`IndexFlatIP`) |
| LLM Inference | Groq API (`openai/gpt-oss-120b` default) | Groq API (`openai/gpt-oss-120b` default) |
| Evaluation | Deterministic IR + Lexical Overlap/F1 + Groq LLM-as-Judge | Same + optional `ragas` & cosine groundedness |
| Data & Charts | NumPy, Pandas, Plotly | NumPy, Pandas, Plotly |
| Config | `python-dotenv` / Streamlit Secrets | Streamlit Cloud Secrets |

> **Note on Groq Models (2026):** Groq deprecated `llama-3.1-8b-instant` and `llama-3.3-70b-versatile` on free/developer tiers in August 2026 (Enterprise-only). DocuMind AI defaults to **`openai/gpt-oss-120b`**, with **`openai/gpt-oss-20b`**, **`qwen/qwen3.8-27b`**, and a custom model ID input.

---

## Architecture & Workflow

```text
  Uploaded PDF(s)
        │
        ▼
  [1. Validate & Extract] ── PyMuPDF (page-by-page, OCR warning, SHA-256 dedupe)
        │
        ▼
  [2. Recursive Chunking] ── RecursiveCharacterTextSplitter (default: 1000 / 200)
        │
        ▼
  [3. Pure-Python Tokens] ── Lowercase alphanumeric + stopword removal
        │
        ▼
  [4. BM25 Lexical Index] ── rank-bm25 BM25Okapi (Lucene non-negative IDF)
        │
        │        User Question ──► Tokenize with same tokenizer
        ▼                              │
  [5. Top-K Retrieval]   ◄─────────────┘ (optional exact doc subset index + threshold)
        │
        ▼
  [6. Grounded Generation] ─ Groq API (temperature=0.0, strict citation prompt)
        │
        ▼
  Answer + Citations + Matched Terms + Evaluation Dashboard
```

---

## Evaluation Metrics (Lexical vs. Embedding-Based)

DocuMind AI strictly separates **lexical metrics** from **embedding/semantic metrics** and never fabricates unavailable scores.

### Deterministic Retrieval Metrics (Always Available, No LLM Required)

Given top-K BM25-retrieved chunks and annotated `relevant_document` + `relevant_pages`:

- **Precision@K (Chunk-level):** Fraction of top-K retrieved chunks from relevant document/pages.
- **Recall@K (Page-level):** Fraction of unique annotated relevant pages retrieved in top-K.
- **MRR (Mean Reciprocal Rank):** `1 / rank` of the first relevant chunk (`0.0` if none found).
- **Context Precision (Rank-sensitive AP):** Mean of `Precision@i` across every relevant rank `i`.
- **Context Recall (Page-level):** Fraction of annotated relevant pages covered by retrieved chunks.

### Answer Quality Metrics (Full RAG Mode)

- **Faithfulness\* (Groq Custom LLM-as-Judge):** Estimated fraction of factual claims supported by retrieved context.
- **Answer Relevance\* (Groq Custom LLM-as-Judge):** Estimated degree to which the answer directly addresses the question.
- **Lexical Context Overlap (Word Heuristic):** Fraction of unique non-stopword tokens in the answer that appear verbatim in the retrieved context. Useful for quick lexical checks — **not** semantic similarity.
- **Answer vs. Ref Token F1 (Word Heuristic):** Bag-of-words F1 overlap between generated answer and reference answer. **Not** embedding similarity.

### Intentionally Disabled in BM25 Mode (`N/A`)

- **Cosine Embedding Groundedness** — Disabled (requires PyTorch / Sentence Transformers).
- **Semantic Reference Similarity** — Disabled (requires PyTorch / Sentence Transformers).
- **RAGAS Metrics** — Disabled in the minimal Windows testing version to avoid heavy transitive dependencies; available when deployed on Linux with the semantic stack.

> \*LLM-as-Judge scores are automated estimates and should be spot-checked by humans. BM25 scores are unbounded lexical relevance heuristics — **not** cosine similarities, probabilities, or accuracy percentages.

---

## Project Structure

```text
DocuMindAI/
├── app.py                  # Complete RAG pipeline (BM25), Streamlit UI & Evaluation Dashboard
├── requirements.txt        # Minimal Windows-compatible dependencies (zero PyTorch/FAISS)
├── README.md               # Setup, BM25 vs. semantic docs & cloud deployment guide
├── .gitignore              # Protects .env, secrets.toml, PDFs, CSVs, and caches
├── .env.example            # Template for environment variables (no real keys)
└── .streamlit/
    └── config.toml         # Clean light theme & server settings (50 MB max upload)
```

---

## Windows Local Setup (`D:\Projects\DocuMindAI`)

Open **PowerShell** in `D:\Projects\DocuMindAI`:

```powershell
cd D:\Projects\DocuMindAI

# Create a fresh Python 3.11 virtual environment (recommended so old torch/faiss packages are not loaded)
py -3.11 -m venv .venv_bm25
.\.venv_bm25\Scripts\Activate.ps1

# Upgrade pip and install minimal Windows-compatible dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you want to clean up an existing `.venv` instead:

```powershell
.\.venv\Scripts\Activate.ps1
pip uninstall -y torch sentence-transformers faiss-cpu scikit-learn ragas langchain-groq langchain-huggingface
pip install -r requirements.txt
```

---

## Environment Variables

Copy `.env.example` to `.env`:

```powershell
copy .env.example .env
```

Edit `.env` and add your Groq API key from [console.groq.com/keys](https://console.groq.com/keys):

```env
GROQ_API_KEY=gsk_your_actual_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

*(Alternatively, enter your key in the sidebar's **Session-only Groq API Key** password box after launching.)*

---

## Running & Testing Locally

```powershell
streamlit run app.py
```

Verify in your browser:

1. **Overview:** Confirms `PURE-PYTHON BM25 EDITION · WINDOWS COMPATIBLE` and zero PyTorch/FAISS imports.
2. **Document Upload:** Upload 1–2 text-based PDFs and click **Process & Index PDFs**. Check pages, chunks, unique vocabulary terms, and processing time.
3. **Chat Assistant:** Ask a question using keywords from the PDF to verify Groq answers, `[Document, p. X]` citations, and matched query terms. Then ask an unrelated question to verify low-match warnings and hallucination refusal.
4. **Context Explorer:** Check query tokens, BM25 score bar chart, and exact matched terms per chunk without calling Groq.
5. **Evaluation Dashboard:** Download the CSV template (or edit inline) with real `relevant_pages`, run both **Retrieval-Only — BM25 Lexical** and **Full RAG — BM25 + Groq + Custom LLM-as-Judge**, tweak `chunk_size`/`chunk_overlap`/`top_k` to compare runs, and export results to CSV.

---

## Later Cloud Deployment (Streamlit Community Cloud / Linux)

You can deploy **this BM25 edition as-is** to Streamlit Community Cloud for fast, lightweight CPU hosting:

1. Push `DocuMindAI` to GitHub (`app.py`, `requirements.txt`, `.streamlit/config.toml` at repo root).
2. On [share.streamlit.io](https://share.streamlit.io), select your repo, branch `main`, main file `app.py`, and Python `3.11` or `3.12`.
3. Under **App settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_key_here"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```
4. Click **Deploy**.

### Optional Semantic Upgrade (Linux / Cloud Only)

On Linux environments without Windows Smart App Control, you can later add dense semantic embeddings (`all-MiniLM-L6-v2` + `faiss-cpu`) and/or **hybrid retrieval (BM25 + FAISS via Reciprocal Rank Fusion)** using:

```txt
--extra-index-url https://download.pytorch.org/whl/cpu
torch>=2.2.0
sentence-transformers>=3.0.0
faiss-cpu>=1.8.0
ragas>=0.4.0
langchain-groq>=0.2.0
langchain-huggingface>=0.1.0
```

> Keeping BM25 in this branch lets you **benchmark lexical BM25 vs. dense FAISS embeddings** side-by-side in an interview — a major bonus talking point!

---

## Security & Privacy

- API keys are read from `.env`, Streamlit secrets, or masked session-only input and never logged or printed.
- PDF parsing, chunking, tokenization, and BM25 indexing run locally inside Python.
- **Data disclosure:** Retrieved context snippets and user questions are sent to **Groq API** only for answer generation and optional LLM-as-Judge scoring.
- All dynamic PDF text and filenames inside HTML containers are escaped via `html.escape()`.
- Uploaded CSV files are strictly validated before evaluation; no unsafe deserialization (e.g., `pickle`) is used.

---

## Limitations

- **Lexical matching only:** BM25 matches exact normalized terms rather than synonyms/paraphrases (e.g., searching `"remuneration"` won't match `"salary"` unless semantic embeddings are added).
- **No stemming/lemmatization:** Uses clean alphanumeric tokenization (`"running"` and `"run"` are distinct tokens).
- **Scanned PDFs:** Image-only PDFs require OCR before uploading.
- **Session-scoped storage:** Documents and BM25 indexes live in `st.session_state` and reset on reload/restart.
- **LLM-as-Judge variance:** Automated faithfulness/relevance scores are estimates requiring human verification.

---

## Future Enhancements

- **Hybrid Retrieval (BM25 + Dense Embeddings)** with Reciprocal Rank Fusion (RRF) on Linux/cloud deployments.
- Optional pure-Python stemming (e.g., Porter stemmer) for improved lexical recall.
- Cross-encoder reranking after top-K retrieval.
- OCR fallback (Tesseract) for scanned PDFs.
- Table-aware PDF extraction.

---

## Interview Walkthrough Guide

1. **Why switch cleanly from FAISS/PyTorch to BM25 on Windows?** Engineering pragmatism: keeping security controls intact (Smart App Control) by abstracting the retrieval layer cleanly behind the same chunk-metadata contract and RAG interface.
2. **Why Lucene non-negative IDF in `BM25Okapi`?** Standard `rank_bm25.BM25Okapi` produces negative or zero IDFs when a term appears in `>= N/2` chunks of a small PDF. Lucene smoothing `ln(1 + (N - df + 0.5)/(df + 0.5))` guarantees strictly non-negative relevance while assigning exact `0.0` when no query term matches.
3. **Why keep exact lexical vs. semantic separation in the Evaluation Dashboard?** Honest reporting: word overlap and token F1 are never mislabeled as embedding cosine similarity, and retrieval (`Precision@K`, `Recall@K`, `MRR`, `Context Precision`) is measured separately from generation (`Faithfulness`, `Answer Relevance`).
4. **How do you eliminate hallucinations?** Grounded system prompt, `temperature=0.0`, inline `[Document, p. X]` citations, zero-match refusal warnings, and zero fabricated answers on API errors.
5. **Best production upgrade?** Combine this exact BM25 lexical engine with dense embeddings (`all-MiniLM-L6-v2` + FAISS) using **Reciprocal Rank Fusion** to capture both exact acronyms/IDs and semantic paraphrases.
