"""
DocuMind AI - PDF-Based Retrieval-Augmented Generation (RAG) System
with Evaluation Dashboard (Windows-Compatible Pure-Python BM25 Edition).

Uses pure-Python BM25 lexical retrieval (rank-bm25) instead of native
PyTorch/SentenceTransformers/FAISS binaries so it runs cleanly on Windows
with Smart App Control enabled — zero native ML DLLs required.

For Linux / Streamlit Community Cloud deployment with dense semantic
embeddings (all-MiniLM-L6-v2 + FAISS), see README.md.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pymupdf
import streamlit as st
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    NotFoundError,
    RateLimitError,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# Environment & Application Configuration
# ---------------------------------------------------------------------------
load_dotenv()

APP_TITLE = "DocuMind AI"
APP_SUBTITLE = "Intelligent PDF Question Answering with Retrieval-Augmented Generation"
RETRIEVER_NAME = "BM25Okapi (pure Python, Lucene non-negative IDF)"
RETRIEVER_MODE = "Lexical BM25 (Windows Smart App Control compatible)"

# Production & preview models currently supported on GroqCloud developer/free tiers.
# Note: llama-3.1-8b-instant and llama-3.3-70b-versatile moved to Enterprise-only
# in August 2026; openai/gpt-oss-120b and openai/gpt-oss-20b are recommended defaults.
DEFAULT_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
ENV_DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are DocuMind AI, a rigorous document question-answering assistant.
Follow these rules strictly:
1. Answer ONLY using facts explicitly supported by the supplied document context.
2. Do NOT use outside knowledge, speculate, or invent facts, numbers, dates, or names.
3. If the supplied context does not contain enough information to answer the question, state clearly:
   "I could not find sufficient information in the uploaded documents to answer this question."
4. Cite sources inline using the format [Document Name, p. X] for every key claim.
5. Clearly distinguish direct factual evidence stated in the text from any cautious inference.
6. Never claim that information exists in a document when it is absent from the supplied context.
7. Be concise, accurate, and well-structured."""

REQUIRED_EVAL_COLUMNS = [
    "question",
    "reference_answer",
    "relevant_document",
    "relevant_pages",
]

SCANNED_PDF_AVG_CHARS_THRESHOLD = 50
SCANNED_PDF_TOTAL_CHARS_THRESHOLD = 100
MAX_PDF_SIZE_MB = 50

# Compact pure-Python English stopword list for cleaner BM25 lexical scoring
STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "done", "for", "from", "had",
    "has", "have", "having", "he", "her", "here", "hers", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "may", "me", "might", "more",
    "most", "my", "no", "nor", "not", "of", "on", "once", "only", "or", "other",
    "our", "ours", "out", "over", "own", "same", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "theirs", "them", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "would", "you", "your", "yours",
}


# ---------------------------------------------------------------------------
# Security & Configuration Helpers
# ---------------------------------------------------------------------------
def get_configured_api_key(session_key: str = "") -> Tuple[str, str]:
    """
    Resolve Groq API key without exposing or logging its value.
    Returns (api_key, source_label).
    """
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key, "Environment variable (GROQ_API_KEY)"

    try:
        if "GROQ_API_KEY" in st.secrets:
            secret_val = str(st.secrets["GROQ_API_KEY"]).strip()
            if secret_val:
                return secret_val, "Streamlit secrets (GROQ_API_KEY)"
    except Exception:
        # st.secrets raises if no secrets.toml exists locally; safe to ignore.
        pass

    clean_session = session_key.strip()
    if clean_session:
        return clean_session, "Session-only input (not persisted)"

    return "", "Not configured"


def format_file_size(num_bytes: int) -> str:
    """Format byte size into a human-readable string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 ** 2):.2f} MB"


def compute_sha256_short(data: bytes) -> str:
    """Return a short deterministic SHA-256 hash for document deduplication."""
    return hashlib.sha256(data).hexdigest()[:12]


# ---------------------------------------------------------------------------
# PDF Validation & Extraction (PyMuPDF)
# ---------------------------------------------------------------------------
def validate_pdf_bytes(file_name: str, file_bytes: bytes) -> Tuple[bool, str]:
    """Validate uploaded PDF bytes before opening with PyMuPDF."""
    if not file_name.lower().endswith(".pdf"):
        return False, "Invalid file extension. Only .pdf files are supported."
    if not file_bytes or len(file_bytes) == 0:
        return False, "Uploaded file is empty (0 bytes)."
    if len(file_bytes) > MAX_PDF_SIZE_MB * 1024 * 1024:
        return False, f"File exceeds the {MAX_PDF_SIZE_MB} MB upload limit."
    if not file_bytes.lstrip()[:8].startswith(b"%PDF-"):
        return False, "File header does not match a valid PDF document (%PDF-)."
    return True, "OK"


def extract_pdf_pages(file_name: str, file_bytes: bytes) -> Dict[str, Any]:
    """
    Extract text page-by-page using PyMuPDF while handling corrupted,
    password-protected, empty, and scanned/image-only PDFs gracefully.
    """
    start_time = time.perf_counter()
    is_valid, reason = validate_pdf_bytes(file_name, file_bytes)
    if not is_valid:
        return {
            "success": False,
            "error": reason,
            "document": file_name,
            "size_bytes": len(file_bytes),
            "processing_time_s": time.perf_counter() - start_time,
        }

    doc_id = compute_sha256_short(file_bytes)
    pages: List[Dict[str, Any]] = []
    empty_pages = 0
    total_chars = 0

    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf:
            if pdf.is_encrypted:
                # Try empty password (some PDFs are permission-restricted without user password)
                if not pdf.authenticate(""):
                    return {
                        "success": False,
                        "error": (
                            "This PDF is password-protected. Please remove the password "
                            "before uploading."
                        ),
                        "document": file_name,
                        "size_bytes": len(file_bytes),
                        "processing_time_s": time.perf_counter() - start_time,
                    }

            page_count = pdf.page_count
            if page_count == 0:
                return {
                    "success": False,
                    "error": "PDF contains zero pages.",
                    "document": file_name,
                    "size_bytes": len(file_bytes),
                    "processing_time_s": time.perf_counter() - start_time,
                }

            for idx in range(page_count):
                page_num = idx + 1
                raw_text = pdf.load_page(idx).get_text("text") or ""
                cleaned = raw_text.strip()
                char_len = len(cleaned)
                if char_len == 0:
                    empty_pages += 1
                total_chars += char_len
                pages.append(
                    {
                        "doc_id": doc_id,
                        "document": file_name,
                        "page": page_num,
                        "text": cleaned,
                        "char_count": char_len,
                    }
                )
    except Exception as exc:
        return {
            "success": False,
            "error": f"Failed to parse PDF (corrupted or unsupported format): {exc}",
            "document": file_name,
            "size_bytes": len(file_bytes),
            "processing_time_s": time.perf_counter() - start_time,
        }

    avg_chars_per_page = total_chars / len(pages) if pages else 0.0
    needs_ocr = (
        total_chars < SCANNED_PDF_TOTAL_CHARS_THRESHOLD
        or avg_chars_per_page < SCANNED_PDF_AVG_CHARS_THRESHOLD
    )
    warning = None
    if total_chars == 0:
        warning = (
            "No extractable text found. This appears to be a scanned/image-only PDF "
            "and requires OCR (e.g., Tesseract or Adobe OCR) before indexing."
        )
    elif needs_ocr:
        warning = (
            f"Very little text extracted ({total_chars} chars across {len(pages)} pages, "
            f"avg {avg_chars_per_page:.0f} chars/page). Portions of this PDF may be scanned "
            "images requiring OCR."
        )

    return {
        "success": True,
        "doc_id": doc_id,
        "document": file_name,
        "size_bytes": len(file_bytes),
        "page_count": len(pages),
        "empty_pages": empty_pages,
        "total_chars": total_chars,
        "pages": pages,
        "needs_ocr": needs_ocr,
        "warning": warning,
        "processing_time_s": time.perf_counter() - start_time,
    }


# ---------------------------------------------------------------------------
# Text Chunking (LangChain RecursiveCharacterTextSplitter)
# ---------------------------------------------------------------------------
def chunk_document_pages(
    pages: Sequence[Dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Dict[str, Any]]:
    """
    Split extracted PDF pages into overlapping chunks while preserving
    document ID, filename, and 1-indexed page number.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be strictly smaller than chunk size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    chunks: List[Dict[str, Any]] = []
    for page in pages:
        text = (page.get("text") or "").strip()
        if not text:
            continue
        split_texts = splitter.split_text(text)
        local_idx = 0
        for part in split_texts:
            cleaned = part.strip()
            if not cleaned:
                continue
            local_idx += 1
            chunks.append(
                {
                    "chunk_id": f"{page['doc_id']}_p{page['page']}_c{local_idx}",
                    "doc_id": page["doc_id"],
                    "document": page["document"],
                    "page": int(page["page"]),
                    "chunk_index_on_page": local_idx,
                    "char_count": len(cleaned),
                    "text": cleaned,
                }
            )
    return chunks


# ---------------------------------------------------------------------------
# Pure-Python BM25 Lexical Indexing & Retrieval (rank-bm25)
# ---------------------------------------------------------------------------
def tokenize_text(text: str, remove_stopwords: bool = True) -> List[str]:
    """
    Tokenize text into lowercase alphanumeric terms for BM25 retrieval.
    Preserves numbers, versions, and acronyms (e.g., 'gpt', '4o', '2026', 'q4').
    Falls back to keeping stopwords if filtering removes every token.
    """
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    if not tokens:
        return []
    if not remove_stopwords:
        return tokens
    filtered = [t for t in tokens if t not in STOPWORDS]
    return filtered if filtered else tokens


def build_bm25_index(tokenized_corpus: Sequence[Sequence[str]]) -> Optional[BM25Okapi]:
    """
    Build a BM25Okapi index with standard Lucene non-negative IDF smoothing:
        IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

    Why: Default rank_bm25.BM25Okapi can produce negative or zero IDFs on tiny
    corpora (e.g., 1–2 chunks or single-page PDFs). Lucene IDF stays strictly
    non-negative while keeping exact score 0.0 when no query term matches.
    """
    if not tokenized_corpus:
        return None
    non_empty_corpus = [list(doc) for doc in tokenized_corpus]
    if all(len(doc) == 0 for doc in non_empty_corpus):
        return None

    bm25 = BM25Okapi(non_empty_corpus)
    n_docs = bm25.corpus_size
    df_counts: Counter = Counter()
    for doc_tokens in non_empty_corpus:
        for term in set(doc_tokens):
            df_counts[term] += 1

    bm25.idf = {
        term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for term, freq in df_counts.items()
    }
    return bm25


def compute_vocab_stats(tokenized_corpus: Sequence[Sequence[str]]) -> Dict[str, int]:
    """Return total token count and unique vocabulary size across indexed chunks."""
    vocab: Set[str] = set()
    total_tokens = 0
    for doc_tokens in tokenized_corpus:
        total_tokens += len(doc_tokens)
        vocab.update(doc_tokens)
    return {"vocab_size": len(vocab), "total_tokens": total_tokens}


def retrieve_top_k(
    query: str,
    bm25_index: Optional[BM25Okapi],
    chunks: Sequence[Dict[str, Any]],
    tokenized_chunks: Sequence[Sequence[str]],
    top_k: int = 4,
    score_threshold: float = 0.0,
    allowed_documents: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Retrieve top-K lexically relevant chunks using BM25 ranking.

    When allowed_documents is specified, builds an exact subset BM25Okapi index
    over only the matching chunks so IDF weighting and top-K ranking stay
    strictly scoped to the selected documents.

    Returns (results_list, retrieval_latency_ms).
    """
    start_time = time.perf_counter()
    clean_query = (query or "").strip()
    if not clean_query or not chunks or not tokenized_chunks:
        return [], (time.perf_counter() - start_time) * 1000.0

    # Verify strict 1:1 alignment between chunk metadata and tokenized corpus
    if len(chunks) != len(tokenized_chunks):
        raise RuntimeError(
            f"BM25 index mismatch: chunks={len(chunks)}, "
            f"tokenized_chunks={len(tokenized_chunks)}."
        )

    query_tokens = tokenize_text(clean_query, remove_stopwords=True)
    if not query_tokens:
        return [], (time.perf_counter() - start_time) * 1000.0
    query_token_set = set(query_tokens)

    if allowed_documents is not None and len(allowed_documents) > 0:
        allowed_set = set(allowed_documents)
        candidate_indices = [i for i, c in enumerate(chunks) if c["document"] in allowed_set]
        if not candidate_indices:
            return [], (time.perf_counter() - start_time) * 1000.0
        subset_tokens = [tokenized_chunks[i] for i in candidate_indices]
        active_bm25 = build_bm25_index(subset_tokens)
        if active_bm25 is None:
            return [], (time.perf_counter() - start_time) * 1000.0
        raw_scores = active_bm25.get_scores(query_tokens)
        scored_pairs = [
            (candidate_indices[local_i], float(score))
            for local_i, score in enumerate(raw_scores)
        ]
    else:
        active_bm25 = bm25_index if bm25_index is not None else build_bm25_index(tokenized_chunks)
        if active_bm25 is None or active_bm25.corpus_size != len(chunks):
            active_bm25 = build_bm25_index(tokenized_chunks)
        if active_bm25 is None:
            return [], (time.perf_counter() - start_time) * 1000.0
        raw_scores = active_bm25.get_scores(query_tokens)
        scored_pairs = [(i, float(score)) for i, score in enumerate(raw_scores)]

    # Deterministic tie-breaking: higher BM25 score first, then original chunk order
    scored_pairs.sort(key=lambda item: (-item[1], item[0]))
    k = max(1, int(top_k))
    top_pairs = scored_pairs[: min(k, len(scored_pairs))]

    results: List[Dict[str, Any]] = []
    for rank, (chunk_idx, score_raw) in enumerate(top_pairs, start=1):
        meta = chunks[chunk_idx]
        chunk_tokens_set = set(tokenized_chunks[chunk_idx])
        matched_terms = sorted(query_token_set.intersection(chunk_tokens_set))
        score_f = max(0.0, float(score_raw)) if matched_terms else 0.0
        passes_threshold = bool(matched_terms) and (score_f >= float(score_threshold))
        results.append(
            {
                "rank": rank,
                "score": score_f,
                "passes_threshold": passes_threshold,
                "matched_terms": matched_terms,
                "chunk_id": meta["chunk_id"],
                "doc_id": meta["doc_id"],
                "document": meta["document"],
                "page": meta["page"],
                "char_count": meta["char_count"],
                "text": meta["text"],
            }
        )

    latency_ms = (time.perf_counter() - start_time) * 1000.0
    return results, latency_ms


# ---------------------------------------------------------------------------
# LLM Answer Generation (Groq Official SDK)
# ---------------------------------------------------------------------------
def build_grounded_user_prompt(question: str, context_chunks: Sequence[Dict[str, Any]]) -> str:
    """Format retrieved chunks and user question into a grounded prompt."""
    context_blocks = []
    for chunk in context_chunks:
        header = (
            f"[Source {chunk['rank']} | Document: {chunk['document']} | "
            f"Page: {chunk['page']} | BM25 Score: {chunk['score']:.3f}]"
        )
        context_blocks.append(f"{header}\n{chunk['text']}")
    joined_context = "\n\n---\n\n".join(context_blocks)
    return (
        f"DOCUMENT CONTEXT:\n\n{joined_context}\n\n"
        f"USER QUESTION:\n{question.strip()}\n\n"
        "Answer strictly based on the DOCUMENT CONTEXT above. "
        "Include inline citations like [Document Name, p. X]."
    )


def format_groq_error(exc: Exception, model_name: str) -> str:
    """Translate Groq SDK exceptions into clear, actionable user messages."""
    if isinstance(exc, AuthenticationError):
        return (
            "Authentication failed (HTTP 401): The configured Groq API key is invalid "
            "or revoked. Check GROQ_API_KEY and try again."
        )
    if isinstance(exc, RateLimitError):
        return (
            "Rate limit reached (HTTP 429): Groq API quota or rate limit exceeded. "
            "Please wait a moment or switch to a smaller model (e.g., openai/gpt-oss-20b)."
        )
    if isinstance(exc, NotFoundError):
        return (
            f"Model unavailable (HTTP 404): Model '{model_name}' was not found or may be "
            "deprecated/restricted for your account. Try 'openai/gpt-oss-120b' or "
            "'openai/gpt-oss-20b'."
        )
    if isinstance(exc, APITimeoutError):
        return "Request timed out while contacting Groq API. Please retry."
    if isinstance(exc, APIConnectionError):
        return "Network error: Could not connect to Groq API. Check internet access."
    if isinstance(exc, APIError):
        return f"Groq API error: {exc}"
    return f"Unexpected LLM generation error: {exc}"


def generate_grounded_answer(
    question: str,
    context_chunks: Sequence[Dict[str, Any]],
    api_key: str,
    model_name: str,
    temperature: float = 0.0,
    max_tokens: int = 2048,
) -> Dict[str, Any]:
    """
    Generate a context-grounded answer using Groq API.
    Never returns fabricated text if the API call fails.
    """
    start_time = time.perf_counter()
    if not api_key:
        return {
            "success": False,
            "answer": None,
            "error": (
                "Groq API key is not configured. Set GROQ_API_KEY in your .env file, "
                "Streamlit secrets, or the sidebar session-only input."
            ),
            "generation_latency_ms": (time.perf_counter() - start_time) * 1000.0,
            "usage": None,
        }

    if not context_chunks:
        return {
            "success": True,
            "answer": (
                "No retrieved document chunks matched your query terms above the "
                "configured BM25 threshold. Try rephrasing with keywords present in "
                "the document, lowering the minimum BM25 score, or uploading a relevant PDF."
            ),
            "error": None,
            "generation_latency_ms": (time.perf_counter() - start_time) * 1000.0,
            "usage": None,
            "skipped_llm": True,
        }

    user_prompt = build_grounded_user_prompt(question, context_chunks)
    try:
        client = Groq(api_key=api_key, timeout=60.0)
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = (completion.choices[0].message.content or "").strip()
        if not content:
            return {
                "success": False,
                "answer": None,
                "error": (
                    "The model returned an empty response. If using a reasoning model, "
                    "try increasing max_tokens or switching models."
                ),
                "generation_latency_ms": (time.perf_counter() - start_time) * 1000.0,
                "usage": None,
            }

        usage_info = None
        if getattr(completion, "usage", None) is not None:
            usage_info = {
                "prompt_tokens": completion.usage.prompt_tokens,
                "completion_tokens": completion.usage.completion_tokens,
                "total_tokens": completion.usage.total_tokens,
            }

        return {
            "success": True,
            "answer": content,
            "error": None,
            "generation_latency_ms": (time.perf_counter() - start_time) * 1000.0,
            "usage": usage_info,
            "skipped_llm": False,
        }
    except Exception as exc:
        return {
            "success": False,
            "answer": None,
            "error": format_groq_error(exc, model_name),
            "generation_latency_ms": (time.perf_counter() - start_time) * 1000.0,
            "usage": None,
        }


# ---------------------------------------------------------------------------
# Evaluation Metrics (Deterministic IR + Pure-Python Lexical + LLM-as-Judge)
# ---------------------------------------------------------------------------
def parse_relevant_pages(raw_value: Any) -> Set[int]:
    """Parse page numbers from values like '1, 2, 4', '3', or '2;5' into a set of ints."""
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return set()
    text = str(raw_value).strip()
    if not text:
        return set()
    nums = re.findall(r"\d+", text)
    return {int(n) for n in nums if int(n) > 0}


def validate_eval_dataframe(df: pd.DataFrame) -> Tuple[bool, str, Optional[pd.DataFrame]]:
    """Validate uploaded or edited evaluation dataset DataFrame."""
    if df is None or df.empty:
        return False, "Evaluation dataset is empty.", None

    normalized = df.copy()
    normalized.columns = [str(c).strip().lower() for c in normalized.columns]

    missing = [col for col in REQUIRED_EVAL_COLUMNS if col not in normalized.columns]
    if missing:
        return False, f"Missing required columns: {', '.join(missing)}", None

    clean_rows = []
    for idx, row in normalized.iterrows():
        q = str(row["question"] if pd.notna(row["question"]) else "").strip()
        ref = str(row["reference_answer"] if pd.notna(row["reference_answer"]) else "").strip()
        doc = str(row["relevant_document"] if pd.notna(row["relevant_document"]) else "").strip()
        pages_set = parse_relevant_pages(row["relevant_pages"])

        if not q:
            continue
        if not pages_set:
            return (
                False,
                f"Row {idx + 1} ('{q[:40]}...') has no valid positive page numbers in 'relevant_pages'.",
                None,
            )
        clean_rows.append(
            {
                "question": q,
                "reference_answer": ref,
                "relevant_document": doc,
                "relevant_pages": ", ".join(str(p) for p in sorted(pages_set)),
            }
        )

    if not clean_rows:
        return False, "No valid evaluation rows found (questions cannot be blank).", None

    return True, "OK", pd.DataFrame(clean_rows)


def is_chunk_relevant(
    chunk: Dict[str, Any],
    relevant_doc: str,
    relevant_pages: Set[int],
) -> bool:
    """Return True if a retrieved chunk matches the annotated relevant document and page."""
    if chunk.get("page") not in relevant_pages:
        return False
    target_doc = (relevant_doc or "").strip().lower()
    if not target_doc:
        return True
    return str(chunk.get("document", "")).strip().lower() == target_doc


def compute_retrieval_metrics(
    retrieved_chunks: Sequence[Dict[str, Any]],
    relevant_doc: str,
    relevant_pages: Set[int],
    k: int,
) -> Dict[str, float]:
    """
    Compute exact, reproducible IR retrieval metrics for a single query.

    - precision_at_k: fraction of top-K retrieved chunks from relevant pages
    - recall_at_k: fraction of annotated relevant pages covered in top-K
    - mrr: reciprocal rank (1/r) of the first relevant chunk, else 0.0
    - context_precision: average precision across relevant ranks (rank-sensitive AP)
    - context_recall: page-level recall (deterministic lexical retrieval mode)
    """
    effective_k = max(1, int(k))
    top_chunks = list(retrieved_chunks)[:effective_k]
    if not relevant_pages:
        return {
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
        }

    relevance_flags = [
        1 if is_chunk_relevant(c, relevant_doc, relevant_pages) else 0
        for c in top_chunks
    ]
    num_relevant_chunks = sum(relevance_flags)
    precision_at_k = num_relevant_chunks / effective_k

    retrieved_relevant_pages = {
        int(c["page"])
        for c, flag in zip(top_chunks, relevance_flags)
        if flag == 1
    }
    recall_at_k = len(retrieved_relevant_pages) / len(relevant_pages)

    mrr = 0.0
    for rank_idx, flag in enumerate(relevance_flags, start=1):
        if flag == 1:
            mrr = 1.0 / rank_idx
            break

    running_rel = 0
    precision_sum = 0.0
    for rank_idx, flag in enumerate(relevance_flags, start=1):
        if flag == 1:
            running_rel += 1
            precision_sum += running_rel / rank_idx
    context_precision = precision_sum / num_relevant_chunks if num_relevant_chunks > 0 else 0.0

    return {
        "precision_at_k": float(precision_at_k),
        "recall_at_k": float(recall_at_k),
        "mrr": float(mrr),
        "context_precision": float(context_precision),
        "context_recall": float(recall_at_k),
    }


def compute_lexical_answer_metrics(
    answer: str,
    retrieved_contexts: Sequence[str],
    reference_answer: str = "",
) -> Dict[str, Optional[float]]:
    """
    Compute pure-Python LEXICAL quality heuristics (NOT embedding/semantic similarity!).

    - lexical_context_overlap: fraction of unique non-stopword answer tokens
      present in the retrieved context (high overlap suggests lexical grounding;
      cannot verify paraphrasing or negation).
    - answer_ref_token_f1: standard bag-of-words token F1 between generated answer
      and reference answer (returns None if no reference answer is supplied).
    """
    ans_tokens = tokenize_text(answer, remove_stopwords=True)
    if not ans_tokens:
        return {"lexical_context_overlap": None, "answer_ref_token_f1": None}

    # Remove inline citation boilerplate words only indirectly by checking full context + doc tokens
    lexical_overlap: Optional[float] = None
    ctx_tokens: Set[str] = set()
    for ctx in retrieved_contexts:
        ctx_tokens.update(tokenize_text(ctx, remove_stopwords=True))
    if ctx_tokens:
        ans_unique = set(ans_tokens)
        supported = ans_unique.intersection(ctx_tokens)
        lexical_overlap = float(len(supported) / len(ans_unique)) if ans_unique else None

    token_f1: Optional[float] = None
    ref_tokens = tokenize_text(reference_answer, remove_stopwords=True)
    if ref_tokens:
        ans_counts = Counter(ans_tokens)
        ref_counts = Counter(ref_tokens)
        common = sum((ans_counts & ref_counts).values())
        if common == 0:
            token_f1 = 0.0
        else:
            prec = common / len(ans_tokens)
            rec = common / len(ref_tokens)
            token_f1 = float(2.0 * prec * rec / (prec + rec))

    return {
        "lexical_context_overlap": lexical_overlap,
        "answer_ref_token_f1": token_f1,
    }


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Safely extract the first JSON object from an LLM judge response."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def custom_llm_judge(
    question: str,
    answer: str,
    contexts: Sequence[str],
    reference_answer: str,
    api_key: str,
    model_name: str,
) -> Dict[str, Optional[float]]:
    """
    Pure-Groq LLM-as-Judge estimating faithfulness and answer relevance in [0.0, 1.0].
    Requires no PyTorch, RAGAS, or native ML libraries. Never fabricates scores.
    """
    empty_res: Dict[str, Optional[float]] = {
        "faithfulness": None,
        "answer_relevance": None,
        "judge_note": None,
    }
    if not api_key or not answer:
        return empty_res

    joined_ctx = "\n\n".join(f"[Context {i+1}] {c[:1200]}" for i, c in enumerate(contexts))
    judge_prompt = f"""You are a strict RAG evaluation judge.
Score the following assistant answer between 0.0 and 1.0 on two metrics:
1. "faithfulness": Fraction of factual claims in the Answer that are directly supported by the Context (1.0 = fully grounded, 0.0 = completely unsupported/hallucinated).
2. "answer_relevance": How directly, completely, and concisely the Answer addresses the Question (1.0 = directly answers, 0.0 = off-topic/evasive).

Return ONLY a valid JSON object with keys "faithfulness", "answer_relevance", and "brief_reason". No markdown fences.

Question: {question}
Reference Answer (for context only): {reference_answer or 'N/A'}
Retrieved Context:
{joined_ctx}

Generated Answer:
{answer}"""

    try:
        client = Groq(api_key=api_key, timeout=60.0)
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "Return only valid JSON with numeric scores between 0.0 and 1.0."},
                {"role": "user", "content": judge_prompt},
            ],
            temperature=0.0,
            max_tokens=512,
        )
        raw = (resp.choices[0].message.content or "").strip()
        data = extract_json_object(raw)
        if not data:
            return {**empty_res, "judge_note": "Could not parse JSON from judge output."}

        def _clamp(val: Any) -> Optional[float]:
            try:
                f = float(val)
                return float(np.clip(f, 0.0, 1.0))
            except Exception:
                return None

        return {
            "faithfulness": _clamp(data.get("faithfulness")),
            "answer_relevance": _clamp(data.get("answer_relevance")),
            "judge_note": str(data.get("brief_reason", ""))[:200] or None,
        }
    except Exception as exc:
        return {**empty_res, "judge_note": f"Judge error: {exc}"}


# ---------------------------------------------------------------------------
# Session State Management
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize all session-state keys cleanly."""
    defaults: Dict[str, Any] = {
        "documents": {},  # doc_id -> metadata dict (including extracted pages)
        "chunks": [],  # master chunk metadata aligned 1:1 with tokenized_chunks & BM25
        "tokenized_chunks": [],  # parallel list of token lists aligned with chunks
        "bm25_index": None,  # rank_bm25.BM25Okapi instance (Lucene non-negative IDF)
        "vocab_size": 0,
        "total_tokens": 0,
        "chat_history": [],
        "last_explorer_query": "",
        "eval_dataset_df": pd.DataFrame(columns=REQUIRED_EVAL_COLUMNS),
        "eval_results_df": None,
        "eval_history": [],
        "eval_evaluator_label": "",
        "eval_status_note": "",
        "chunk_size_active": 1000,
        "chunk_overlap_active": 200,
        "confirm_clear_docs": False,
        "session_api_key": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def sync_bm25_state(chunks: List[Dict[str, Any]], tokenized_chunks: List[List[str]]) -> None:
    """Rebuild BM25 index and vocab statistics atomically from aligned chunk/token lists."""
    st.session_state.chunks = chunks
    st.session_state.tokenized_chunks = tokenized_chunks
    st.session_state.bm25_index = build_bm25_index(tokenized_chunks)
    stats = compute_vocab_stats(tokenized_chunks)
    st.session_state.vocab_size = stats["vocab_size"]
    st.session_state.total_tokens = stats["total_tokens"]


def rebuild_index_from_documents(chunk_size: int, chunk_overlap: int) -> None:
    """Re-chunk and re-index all stored documents using updated chunk settings."""
    all_pages: List[Dict[str, Any]] = []
    for doc_meta in st.session_state.documents.values():
        all_pages.extend(doc_meta["pages"])

    if not all_pages:
        sync_bm25_state([], [])
        st.session_state.chunk_size_active = chunk_size
        st.session_state.chunk_overlap_active = chunk_overlap
        return

    new_chunks = chunk_document_pages(all_pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    counts_by_doc: Dict[str, int] = {}
    for c in new_chunks:
        counts_by_doc[c["doc_id"]] = counts_by_doc.get(c["doc_id"], 0) + 1
    for doc_id, meta in st.session_state.documents.items():
        meta["chunk_count"] = counts_by_doc.get(doc_id, 0)

    new_tokenized = [tokenize_text(c["text"], remove_stopwords=True) for c in new_chunks]
    sync_bm25_state(new_chunks, new_tokenized)
    st.session_state.chunk_size_active = chunk_size
    st.session_state.chunk_overlap_active = chunk_overlap


def delete_single_document(doc_id: str) -> None:
    """Remove a single document and rebuild the BM25 index from remaining tokenized chunks."""
    if doc_id not in st.session_state.documents:
        return
    del st.session_state.documents[doc_id]

    rem_chunks = []
    rem_tokens = []
    for c, toks in zip(st.session_state.chunks, st.session_state.tokenized_chunks):
        if c["doc_id"] != doc_id:
            rem_chunks.append(c)
            rem_tokens.append(toks)
    sync_bm25_state(rem_chunks, rem_tokens)


def clear_all_documents() -> None:
    """Clear all documents, BM25 index, chat history, and confirmation flag."""
    st.session_state.documents = {}
    sync_bm25_state([], [])
    st.session_state.chat_history = []
    st.session_state.confirm_clear_docs = False


# ---------------------------------------------------------------------------
# UI Styling Helpers
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply clean, restrained, modern styling on top of Streamlit theme."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 3.75rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        .dm-hero {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
            color: #FFFFFF;
            padding: 1.65rem 2rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            border: 1px solid rgba(255, 255, 255, 0.08);
        }
        .dm-hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: -0.02em;
        }
        .dm-hero p {
            margin: 0;
            color: #CBD5E1;
            font-size: 1rem;
        }
        .dm-badge {
            display: inline-block;
            background: rgba(96, 165, 250, 0.18);
            color: #BFDBFE;
            border: 1px solid rgba(147, 197, 253, 0.3);
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.6rem;
        }
        .dm-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .dm-metric-label {
            color: #64748B;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .dm-metric-value {
            color: #0F172A;
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .dm-metric-sub {
            color: #64748B;
            font-size: 0.78rem;
            margin-top: 0.2rem;
        }
        .dm-step-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.75rem 0 1.1rem 0;
        }
        @media (max-width: 900px) {
            .dm-step-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        .dm-step {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #2563EB;
            border-radius: 10px;
            padding: 0.75rem 0.85rem;
        }
        .dm-step-num {
            color: #2563EB;
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .dm-step-title {
            color: #0F172A;
            font-size: 0.9rem;
            font-weight: 600;
            margin: 0.15rem 0;
        }
        .dm-step-desc {
            color: #64748B;
            font-size: 0.76rem;
            line-height: 1.3;
        }
        .dm-chunk-box {
            background: #F8FAFC;
            border-left: 3px solid #2563EB;
            border-radius: 6px;
            padding: 0.75rem 0.95rem;
            font-size: 0.88rem;
            line-height: 1.5;
            color: #1E293B;
            white-space: pre-wrap;
        }
        .dm-pill {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            margin-right: 0.35rem;
        }
        .dm-pill-blue { background: #DBEAFE; color: #1E40AF; }
        .dm-pill-green { background: #DCFCE7; color: #166534; }
        .dm-pill-amber { background: #FEF3C7; color: #92400E; }
        .dm-pill-gray { background: #F1F5F9; color: #475569; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, sub: str = "") -> None:
    """Render a compact, crisp KPI card."""
    sub_html = f'<div class="dm-metric-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="dm-card">
            <div class="dm-metric-label">{label}</div>
            <div class="dm-metric-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar Renderer
# ---------------------------------------------------------------------------
def render_sidebar() -> Dict[str, Any]:
    """Render application sidebar controls and return active configuration."""
    with st.sidebar:
        st.markdown(f"## 📄 {APP_TITLE}")
        st.caption("Pure-Python BM25 Edition (Windows-Compatible)")
        st.divider()

        # --- LLM Configuration ---
        st.markdown("### LLM Configuration (Groq)")
        env_key, _ = get_configured_api_key("")
        if env_key:
            _, key_source = get_configured_api_key("")
            st.success(f"API Key: {key_source}")
        else:
            st.warning("GROQ_API_KEY not found in env/secrets.")
            st.session_state.session_api_key = st.text_input(
                "Session-only Groq API Key",
                value=st.session_state.session_api_key,
                type="password",
                help="Stored only in memory for this session. Never logged or persisted.",
                placeholder="gsk_...",
            )

        active_key, active_source = get_configured_api_key(st.session_state.session_api_key)

        model_options = list(DEFAULT_GROQ_MODELS)
        if ENV_DEFAULT_MODEL not in model_options:
            model_options.insert(0, ENV_DEFAULT_MODEL)
        model_options.append("Custom model ID...")

        default_idx = model_options.index(ENV_DEFAULT_MODEL) if ENV_DEFAULT_MODEL in model_options else 0
        chosen_option = st.selectbox(
            "Groq Model",
            options=model_options,
            index=default_idx,
            help="Production defaults supported on Groq free/developer tiers.",
        )
        if chosen_option == "Custom model ID...":
            selected_model = st.text_input(
                "Enter Groq Model ID",
                value="openai/gpt-oss-120b",
            ).strip() or "openai/gpt-oss-120b"
        else:
            selected_model = chosen_option

        st.caption("Temperature is locked to **0.0** for deterministic, context-grounded answers.")
        st.divider()

        # --- Retrieval Controls ---
        st.markdown("### Retrieval Controls (BM25)")
        top_k = st.slider(
            "Top-K Retrieved Chunks",
            min_value=1,
            max_value=10,
            value=4,
            step=1,
            help="Number of highest-scoring BM25 chunks passed to the LLM as context.",
        )
        score_threshold = st.slider(
            "Min BM25 Score Threshold",
            min_value=0.0,
            max_value=10.0,
            value=0.10,
            step=0.10,
            help=(
                "Heuristic cutoff on BM25 lexical score (unbounded, >= 0). "
                "Chunks with zero matched query terms are always scored 0.0."
            ),
        )
        st.caption(
            "Note: BM25 score is a **lexical keyword relevance heuristic**, not a "
            "cosine similarity, probability, or accuracy score."
        )

        doc_names = [m["document"] for m in st.session_state.documents.values()]
        selected_docs = st.multiselect(
            "Filter by Document(s)",
            options=doc_names,
            default=[],
            placeholder="All uploaded documents",
            help="Leave empty to search across all indexed PDFs.",
        )
        st.divider()

        # --- Chunking Controls ---
        st.markdown("### Chunking Strategy")
        chunk_size = st.number_input(
            "Chunk Size (characters)",
            min_value=250,
            max_value=2500,
            value=int(st.session_state.chunk_size_active),
            step=50,
        )
        max_overlap = max(0, min(500, int(chunk_size) - 50))
        default_overlap = min(int(st.session_state.chunk_overlap_active), max_overlap)
        chunk_overlap = st.number_input(
            "Chunk Overlap (characters)",
            min_value=0,
            max_value=max_overlap,
            value=default_overlap,
            step=25,
        )

        config_changed = (
            int(chunk_size) != int(st.session_state.chunk_size_active)
            or int(chunk_overlap) != int(st.session_state.chunk_overlap_active)
        )
        if st.session_state.documents and config_changed:
            if st.button("🔄 Rebuild Index with New Chunks", width="stretch", type="primary"):
                with st.spinner("Re-chunking and rebuilding BM25 index..."):
                    rebuild_index_from_documents(int(chunk_size), int(chunk_overlap))
                st.success("BM25 index rebuilt successfully!")
                st.rerun()
        elif not st.session_state.documents:
            st.session_state.chunk_size_active = int(chunk_size)
            st.session_state.chunk_overlap_active = int(chunk_overlap)

        st.divider()
        st.caption(
            "🔒 **Privacy Notice:** PDF parsing, chunking, and BM25 indexing run locally "
            "in pure Python. Retrieved context snippets are sent to **Groq API** only when "
            "generating answers or running LLM-as-Judge evaluation."
        )

    return {
        "api_key": active_key,
        "api_key_source": active_source,
        "model_name": selected_model,
        "top_k": int(top_k),
        "score_threshold": float(score_threshold),
        "selected_docs": selected_docs,
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
    }


# ---------------------------------------------------------------------------
# Tab A: Overview
# ---------------------------------------------------------------------------
def render_overview_tab(cfg: Dict[str, Any]) -> None:
    st.markdown(
        f"""
        <div class="dm-hero">
            <span class="dm-badge">PURE-PYTHON BM25 EDITION · WINDOWS COMPATIBLE</span>
            <h1>{APP_TITLE}</h1>
            <p>{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    docs = st.session_state.documents
    total_docs = len(docs)
    total_pages = sum(m["page_count"] for m in docs.values())
    total_chunks = len(st.session_state.chunks)
    vocab_size = st.session_state.vocab_size

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Documents", str(total_docs), "Indexed PDFs")
    with c2:
        metric_card("Pages Processed", str(total_pages), "Page-level metadata kept")
    with c3:
        metric_card("Text Chunks", str(total_chunks), f"{st.session_state.chunk_size_active}/{st.session_state.chunk_overlap_active} size/overlap")
    with c4:
        status_label = "Ready" if total_chunks > 0 else "Awaiting PDFs"
        metric_card("BM25 Index", status_label, f"{vocab_size:,} unique terms")

    st.markdown("### How DocuMind AI Works (BM25 Local Testing Mode)")
    st.markdown(
        """
        <div class="dm-step-grid">
            <div class="dm-step">
                <div class="dm-step-num">Step 1</div>
                <div class="dm-step-title">PDF Extraction</div>
                <div class="dm-step-desc">PyMuPDF reads PDFs page by page, preserving page numbers and flagging scanned docs.</div>
            </div>
            <div class="dm-step">
                <div class="dm-step-num">Step 2</div>
                <div class="dm-step-title">Recursive Chunking</div>
                <div class="dm-step-desc">Splits text cleanly on paragraph/sentence boundaries with configurable overlap.</div>
            </div>
            <div class="dm-step">
                <div class="dm-step-num">Step 3</div>
                <div class="dm-step-title">Tokenization</div>
                <div class="dm-step-desc">Pure-Python regex tokenizer normalizes case, preserves numbers/acronyms, and removes stopwords.</div>
            </div>
            <div class="dm-step">
                <div class="dm-step-num">Step 4</div>
                <div class="dm-step-title">BM25 Retrieval</div>
                <div class="dm-step-desc">rank-bm25 (Lucene non-negative IDF) ranks matching chunks with exact document filtering.</div>
            </div>
            <div class="dm-step">
                <div class="dm-step-num">Step 5</div>
                <div class="dm-step-title">Grounded LLM</div>
                <div class="dm-step-desc">Groq API (temp=0) answers strictly from retrieved chunks with inline page citations.</div>
            </div>
            <div class="dm-step">
                <div class="dm-step-num">Step 6</div>
                <div class="dm-step-title">Evaluation</div>
                <div class="dm-step-desc">Measures Precision@K, Recall@K, MRR, Context Precision, lexical overlap, and LLM-as-Judge.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.55, 1])
    with col_left:
        st.markdown("### Active Pipeline Configuration")
        config_df = pd.DataFrame(
            [
                {"Component": "PDF Extractor", "Setting": "PyMuPDF (pymupdf)"},
                {"Component": "Text Splitter", "Setting": f"Recursive ({st.session_state.chunk_size_active} / {st.session_state.chunk_overlap_active} overlap)"},
                {"Component": "Retrieval Engine", "Setting": "BM25Okapi (rank-bm25, pure Python)"},
                {"Component": "IDF Weighting", "Setting": "Lucene non-negative IDF (>= 0)"},
                {"Component": "LLM Model", "Setting": f"Groq — {cfg['model_name']} (temp=0.0)"},
                {"Component": "API Key Status", "Setting": cfg["api_key_source"]},
                {"Component": "Retrieval", "Setting": f"K={cfg['top_k']} | Min BM25={cfg['score_threshold']:.2f} (heuristic)"},
                {"Component": "Embedding / FAISS", "Setting": "Disabled (Windows SAC safe mode)"},
            ]
        )
        st.dataframe(
            config_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Component": st.column_config.TextColumn("Component", width="medium"),
                "Setting": st.column_config.TextColumn("Setting", width="large"),
            },
        )

    with col_right:
        st.markdown("### Design Principles")
        st.markdown(
            """
            - **Windows Smart App Control safe:** Zero PyTorch, Sentence Transformers, or FAISS native DLLs required at startup.
            - **Lexical vs. semantic transparency:** Scores clearly reflect **BM25 keyword matching** rather than embedding cosine similarity.
            - **Exact filtered search:** Document filters build a scoped subset BM25 index so IDF and top-K stay accurate.
            - **Honest evaluation:** Every metric is calculated live from real queries — embedding similarity and RAGAS are never fabricated.
            - **Hallucination controls:** Strict grounding prompt, `temperature=0`, inline page citations, and zero-match warnings.
            """
        )
        if not total_docs:
            st.info("👉 Head over to **Document Upload** to index your first PDF.")


# ---------------------------------------------------------------------------
# Tab B: Document Upload
# ---------------------------------------------------------------------------
def render_upload_tab(cfg: Dict[str, Any]) -> None:
    st.markdown("## Document Upload & Indexing")
    st.write(
        "Upload one or more text-based PDFs. New documents are **appended** to your existing "
        "BM25 index without overwriting previously processed files."
    )

    with st.expander("ℹ️ Why recursive chunking + BM25 lexical indexing?", expanded=False):
        st.markdown(
            f"""
            DocuMind AI uses LangChain's `RecursiveCharacterTextSplitter` with separators
            `["\\n\\n", "\\n", ". ", " ", ""]`:
            - **Current settings:** Chunk size = **{cfg['chunk_size']} chars**, Overlap = **{cfg['chunk_overlap']} chars**.
            - Paragraphs and sentences stay intact whenever possible before splitting smaller units.
            - Overlap prevents important facts sitting at chunk boundaries from being cut in half.
            - Each chunk is tokenized in pure Python and indexed via **`BM25Okapi`** (`rank-bm25`) with
              **Lucene non-negative IDF** so scoring works cleanly even on single-page PDFs.
            - Every chunk retains its `document` name, `doc_id`, and 1-indexed `page` number for citations and evaluation.
            """
        )

    uploaded_files = st.file_uploader(
        "Select PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Maximum {MAX_PDF_SIZE_MB} MB per PDF. Password-protected or corrupted PDFs are rejected safely.",
    )

    if uploaded_files:
        st.markdown(f"**Selected files ({len(uploaded_files)}):**")
        preview_rows = []
        for uf in uploaded_files:
            preview_rows.append(
                {
                    "File Name": uf.name,
                    "Size": format_file_size(uf.size),
                    "Extension Valid": "✅" if uf.name.lower().endswith(".pdf") else "❌",
                }
            )
        st.dataframe(pd.DataFrame(preview_rows), width="stretch", hide_index=True)

        if st.button("🚀 Process & Index PDFs", type="primary"):
            progress_bar = st.progress(0, text="Starting PDF processing...")
            added_count = 0
            skipped_count = 0
            pending_chunks: List[Dict[str, Any]] = []
            pending_tokens: List[List[str]] = []

            for idx, uf in enumerate(uploaded_files):
                progress_bar.progress(
                    idx / len(uploaded_files),
                    text=f"Processing {uf.name} ({idx + 1}/{len(uploaded_files)})...",
                )
                file_bytes = uf.getvalue()
                result = extract_pdf_pages(uf.name, file_bytes)

                if not result["success"]:
                    st.error(f"**{uf.name}**: {result['error']}")
                    skipped_count += 1
                    continue

                doc_id = result["doc_id"]
                if doc_id in st.session_state.documents:
                    st.info(f"**{uf.name}** is already indexed (matching content hash). Skipping duplicate.")
                    skipped_count += 1
                    continue

                if result["warning"]:
                    st.warning(f"**{uf.name}**: {result['warning']}")

                doc_chunks = chunk_document_pages(
                    result["pages"],
                    chunk_size=int(st.session_state.chunk_size_active),
                    chunk_overlap=int(st.session_state.chunk_overlap_active),
                )

                index_start = time.perf_counter()
                doc_tokens = [tokenize_text(c["text"], remove_stopwords=True) for c in doc_chunks]
                pending_chunks.extend(doc_chunks)
                pending_tokens.extend(doc_tokens)
                index_time_s = time.perf_counter() - index_start

                st.session_state.documents[doc_id] = {
                    "doc_id": doc_id,
                    "document": result["document"],
                    "size_bytes": result["size_bytes"],
                    "page_count": result["page_count"],
                    "empty_pages": result["empty_pages"],
                    "total_chars": result["total_chars"],
                    "chunk_count": len(doc_chunks),
                    "needs_ocr": result["needs_ocr"],
                    "warning": result["warning"],
                    "processing_time_s": result["processing_time_s"] + index_time_s,
                    "pdf_extract_s": result["processing_time_s"],
                    "tokenize_time_s": index_time_s,
                    "pages": result["pages"],
                }
                added_count += 1

            if pending_chunks:
                rebuild_start = time.perf_counter()
                all_chunks = list(st.session_state.chunks) + pending_chunks
                all_tokens = list(st.session_state.tokenized_chunks) + pending_tokens
                sync_bm25_state(all_chunks, all_tokens)
                bm25_ms = (time.perf_counter() - rebuild_start) * 1000.0
                progress_bar.progress(1.0, text=f"BM25 index updated ({bm25_ms:.1f} ms).")
            else:
                progress_bar.progress(1.0, text="Processing complete.")

            if added_count > 0:
                st.success(f"Successfully processed and indexed **{added_count}** new PDF(s).")
            elif skipped_count > 0:
                st.warning("No new PDFs were added.")

    st.divider()
    st.markdown("### Indexed Documents")

    docs = st.session_state.documents
    if not docs:
        st.info("No documents indexed yet. Upload PDFs above and click **Process & Index PDFs**.")
        return

    total_chunks = len(st.session_state.chunks)
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        metric_card("Indexed Docs", str(len(docs)))
    with s2:
        metric_card("Total Pages", str(sum(m["page_count"] for m in docs.values())))
    with s3:
        metric_card("Total Chunks", str(total_chunks))
    with s4:
        metric_card("Vocabulary", f"{st.session_state.vocab_size:,}", f"{st.session_state.total_tokens:,} total tokens")

    doc_rows = []
    for m in docs.values():
        status = "Needs OCR / Low Text" if m["needs_ocr"] else ("Indexed" if m["chunk_count"] > 0 else "No Text")
        doc_rows.append(
            {
                "Document": m["document"],
                "ID": m["doc_id"],
                "Size": format_file_size(m["size_bytes"]),
                "Pages": m["page_count"],
                "Empty Pages": m["empty_pages"],
                "Chunks": m["chunk_count"],
                "Processing (s)": round(m["processing_time_s"], 3),
                "Status": status,
            }
        )
    st.dataframe(pd.DataFrame(doc_rows), width="stretch", hide_index=True)

    with st.expander("Manage / Remove Documents", expanded=False):
        for doc_id, meta in list(docs.items()):
            col_a, col_b = st.columns([4, 1])
            col_a.write(
                f"**{meta['document']}** (`{doc_id}`) — {meta['page_count']} pages, "
                f"{meta['chunk_count']} chunks"
            )
            if col_b.button("Remove", key=f"del_{doc_id}"):
                delete_single_document(doc_id)
                st.success(f"Removed {meta['document']}.")
                st.rerun()

        st.divider()
        if not st.session_state.confirm_clear_docs:
            if st.button("🗑️ Clear All Documents & Reset Index"):
                st.session_state.confirm_clear_docs = True
                st.rerun()
        else:
            st.warning("Are you sure? This will remove all indexed PDFs, BM25 tokens, and chat history.")
            cy, cn = st.columns(2)
            if cy.button("Yes, Clear Everything", type="primary"):
                clear_all_documents()
                st.rerun()
            if cn.button("Cancel"):
                st.session_state.confirm_clear_docs = False
                st.rerun()


# ---------------------------------------------------------------------------
# Tab C: Chat Assistant
# ---------------------------------------------------------------------------
def render_chat_tab(cfg: Dict[str, Any]) -> None:
    st.markdown("## Chat Assistant")

    if not st.session_state.chunks or st.session_state.bm25_index is None:
        st.info("No indexed document text available yet. Please upload and process a PDF in **Document Upload**.")
        return

    filter_label = html.escape(", ".join(cfg["selected_docs"]) if cfg["selected_docs"] else "All indexed documents")
    model_label = html.escape(cfg["model_name"])
    st.markdown(
        f'<span class="dm-pill dm-pill-blue">Model: {model_label}</span>'
        f'<span class="dm-pill dm-pill-green">BM25 Top-K: {cfg["top_k"]}</span>'
        f'<span class="dm-pill dm-pill-amber">Min BM25: {cfg["score_threshold"]:.2f}</span>'
        f'<span class="dm-pill dm-pill-gray">Scope: {filter_label}</span>',
        unsafe_allow_html=True,
    )

    if not cfg["api_key"]:
        st.warning(
            "Groq API key is not set. BM25 retrieval still works, but answering requires "
            "`GROQ_API_KEY` (via `.env`, Streamlit secrets, or the sidebar input)."
        )

    col_info, col_clear = st.columns([5, 1])
    with col_info:
        st.caption("Ask natural-language questions grounded strictly in your uploaded PDFs (BM25 lexical retrieval).")
    with col_clear:
        if st.session_state.chat_history and st.button("Clear Chat", width="stretch"):
            st.session_state.chat_history = []
            st.rerun()

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("warning"):
                    st.warning(msg["warning"])
                if msg.get("error"):
                    st.error(msg["error"])

                timings = msg.get("timings")
                if timings:
                    st.caption(
                        f"⏱ Retrieval: **{timings['retrieval_ms']:.1f} ms** · "
                        f"Generation: **{timings['generation_ms']:.0f} ms** · "
                        f"Total: **{timings['total_ms']:.0f} ms**"
                        + (f" · Tokens: {timings['tokens']}" if timings.get("tokens") else "")
                    )

                sources = msg.get("sources") or []
                if sources:
                    unique_citations = sorted({(s["document"], s["page"]) for s in sources})
                    cit_text = " · ".join(f"**{d}** (p. {p})" for d, p in unique_citations)
                    st.caption(f"📚 Sources used: {cit_text}")

                    with st.expander(f"Inspect Retrieved Context ({len(sources)} chunks)"):
                        for s in sources:
                            matched_str = ", ".join(s.get("matched_terms") or []) or "none"
                            st.markdown(
                                f"**Rank #{s['rank']}** — `{s['document']}` · Page **{s['page']}** · "
                                f"BM25 Score: **{s['score']:.3f}** · Matched terms: `{matched_str}`"
                            )
                            st.markdown(
                                f'<div class="dm-chunk-box">{html.escape(s["text"])}</div>',
                                unsafe_allow_html=True,
                            )

    user_query = st.chat_input("Ask a question about your uploaded PDFs...")
    if user_query:
        st.session_state.last_explorer_query = user_query
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching relevant passages (BM25) and generating grounded answer..."):
                    raw_results, retrieval_ms = retrieve_top_k(
                        query=user_query,
                        bm25_index=st.session_state.bm25_index,
                        chunks=st.session_state.chunks,
                        tokenized_chunks=st.session_state.tokenized_chunks,
                        top_k=cfg["top_k"],
                        score_threshold=cfg["score_threshold"],
                        allowed_documents=cfg["selected_docs"] or None,
                    )
                    passed_chunks = [r for r in raw_results if r["passes_threshold"]]
                    warning_msg = None
                    if not passed_chunks:
                        if raw_results and raw_results[0]["score"] > 0:
                            warning_msg = (
                                f"No retrieved chunks met the BM25 threshold ({cfg['score_threshold']:.2f}). "
                                f"Highest BM25 score found was {raw_results[0]['score']:.3f}."
                            )
                        else:
                            warning_msg = (
                                "No matching keywords were found in the indexed PDFs for this query. "
                                "Because BM25 is lexical, try using exact terms present in the document."
                            )

                    llm_out = generate_grounded_answer(
                        question=user_query,
                        context_chunks=passed_chunks,
                        api_key=cfg["api_key"],
                        model_name=cfg["model_name"],
                        temperature=0.0,
                    )
            except Exception as exc:
                llm_out = {
                    "success": False,
                    "answer": None,
                    "error": f"Pipeline error: {exc}",
                    "generation_latency_ms": 0.0,
                    "usage": None,
                }
                raw_results, passed_chunks, retrieval_ms = [], [], 0.0
                warning_msg = None

            total_ms = retrieval_ms + llm_out.get("generation_latency_ms", 0.0)
            tokens_used = llm_out["usage"]["total_tokens"] if llm_out.get("usage") else None

            if llm_out["success"]:
                answer_text = llm_out["answer"]
                st.markdown(answer_text)
                if warning_msg:
                    st.warning(warning_msg)
                error_msg = None
            else:
                answer_text = "⚠️ Answer generation failed."
                st.markdown(answer_text)
                error_msg = llm_out["error"]
                st.error(error_msg)

            st.caption(
                f"⏱ Retrieval: **{retrieval_ms:.1f} ms** · "
                f"Generation: **{llm_out.get('generation_latency_ms', 0.0):.0f} ms** · "
                f"Total: **{total_ms:.0f} ms**"
                + (f" · Tokens: {tokens_used}" if tokens_used else "")
            )

            display_sources = passed_chunks if passed_chunks else raw_results
            if display_sources:
                unique_citations = sorted({(s["document"], s["page"]) for s in display_sources})
                cit_text = " · ".join(f"**{d}** (p. {p})" for d, p in unique_citations)
                st.caption(f"📚 Sources: {cit_text}")

                with st.expander(f"Inspect Retrieved Context ({len(display_sources)} chunks)"):
                    for s in display_sources:
                        badge = "✅ Above threshold" if s["passes_threshold"] else "⚠️ Below threshold"
                        matched_str = ", ".join(s.get("matched_terms") or []) or "none"
                        st.markdown(
                            f"**Rank #{s['rank']}** — `{s['document']}` · Page **{s['page']}** · "
                            f"BM25 Score: **{s['score']:.3f}** · Matched terms: `{matched_str}` · {badge}"
                        )
                        st.markdown(
                            f'<div class="dm-chunk-box">{html.escape(s["text"])}</div>',
                            unsafe_allow_html=True,
                        )

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "warning": warning_msg,
                    "error": error_msg,
                    "sources": display_sources,
                    "timings": {
                        "retrieval_ms": retrieval_ms,
                        "generation_ms": llm_out.get("generation_latency_ms", 0.0),
                        "total_ms": total_ms,
                        "tokens": tokens_used,
                    },
                }
            )


# ---------------------------------------------------------------------------
# Tab D: Retrieved Context Explorer
# ---------------------------------------------------------------------------
def render_explorer_tab(cfg: Dict[str, Any]) -> None:
    st.markdown("## Retrieved Context Explorer")
    st.write(
        "Inspect exactly which chunks **BM25** retrieves for any query, their lexical scores, "
        "and matched keywords — without calling the LLM."
    )

    if not st.session_state.chunks or st.session_state.bm25_index is None:
        st.info("Upload and index at least one PDF first to explore retrieval results.")
        return

    query_input = st.text_input(
        "Query to inspect",
        value=st.session_state.last_explorer_query,
        placeholder="e.g., What are the main findings or methodology described in the document?",
    )

    if st.button("🔍 Inspect Retrieval", type="primary") or (query_input and query_input == st.session_state.last_explorer_query):
        if not query_input.strip():
            st.warning("Enter a query first.")
            return
        st.session_state.last_explorer_query = query_input
        results, latency_ms = retrieve_top_k(
            query=query_input,
            bm25_index=st.session_state.bm25_index,
            chunks=st.session_state.chunks,
            tokenized_chunks=st.session_state.tokenized_chunks,
            top_k=cfg["top_k"],
            score_threshold=cfg["score_threshold"],
            allowed_documents=cfg["selected_docs"] or None,
        )

        if not results:
            st.warning("No chunks found matching your query and document filter.")
            return

        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Chunks Retrieved", str(len(results)), f"Top-K = {cfg['top_k']}")
        with c2:
            passed_count = sum(1 for r in results if r["passes_threshold"])
            metric_card("Above Threshold", str(passed_count), f"Min BM25 = {cfg['score_threshold']:.2f}")
        with c3:
            metric_card("Retrieval Latency", f"{latency_ms:.2f} ms", "Pure-Python BM25")

        query_terms = tokenize_text(query_input, remove_stopwords=True)
        st.caption(f"Query tokens after stopword removal: `{', '.join(query_terms) or 'none'}`")

        chart_df = pd.DataFrame(
            [
                {
                    "Label": f"#{r['rank']} {r['document'][:22]} (p.{r['page']})",
                    "BM25 Score": round(r["score"], 4),
                    "Status": "Above Threshold" if r["passes_threshold"] else "Below Threshold",
                }
                for r in results
            ]
        )
        max_score = max(float(chart_df["BM25 Score"].max()), float(cfg["score_threshold"]), 1.0)
        fig = px.bar(
            chart_df,
            x="BM25 Score",
            y="Label",
            orientation="h",
            color="Status",
            color_discrete_map={"Above Threshold": "#2563EB", "Below Threshold": "#94A3B8"},
            title="BM25 Lexical Scores by Rank (Unbounded Heuristic, Not Cosine Similarity)",
        )
        if cfg["score_threshold"] > 0:
            fig.add_vline(
                x=cfg["score_threshold"],
                line_dash="dash",
                line_color="#D97706",
                annotation_text=f"Threshold {cfg['score_threshold']:.2f}",
            )
        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            height=max(260, 48 * len(results)),
            margin=dict(l=10, r=20, t=45, b=20),
            xaxis_range=[0.0, max_score * 1.15],
        )
        st.plotly_chart(fig, width="stretch")

        st.markdown("### Ranked Chunk Details")
        for r in results:
            pill_cls = "dm-pill-green" if r["passes_threshold"] else "dm-pill-amber"
            pill_txt = "PASSED THRESHOLD" if r["passes_threshold"] else "BELOW THRESHOLD"
            matched_display = html.escape(", ".join(r.get("matched_terms") or []) or "none")
            st.markdown(
                f'<span class="dm-pill dm-pill-blue">Rank #{r["rank"]}</span>'
                f'<span class="dm-pill dm-pill-gray">{html.escape(r["document"])} · p. {r["page"]}</span>'
                f'<span class="dm-pill {pill_cls}">BM25: {r["score"]:.4f} · {pill_txt}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="dm-chunk-box">{html.escape(r["text"])}</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"Chunk ID: `{r['chunk_id']}` · Length: {r['char_count']} chars · "
                f"Matched query terms: `{matched_display}`"
            )
            st.write("")


# ---------------------------------------------------------------------------
# Tab E: Evaluation Dashboard
# ---------------------------------------------------------------------------
def build_eval_template_csv() -> bytes:
    """Create a CSV template referencing an uploaded PDF filename when available."""
    doc_name = (
        next(iter(st.session_state.documents.values()))["document"]
        if st.session_state.documents
        else "your_document.pdf"
    )
    sample_df = pd.DataFrame(
        [
            {
                "question": "Replace with a real question about your uploaded PDF",
                "reference_answer": "Replace with the concise expected answer from the document",
                "relevant_document": doc_name,
                "relevant_pages": "1",
            }
        ]
    )
    return sample_df.to_csv(index=False).encode("utf-8")


def render_evaluation_tab(cfg: Dict[str, Any]) -> None:
    st.markdown("## RAG Evaluation Dashboard")
    st.write(
        "Evaluate **BM25 lexical retrieval** and answer quality using **real test questions** "
        "against your indexed PDFs. All metrics are computed live — no hardcoded, mocked, "
        "or fabricated embedding scores."
    )

    st.info(
        "ℹ️ **BM25 Windows-Compatible Mode:** Retrieval metrics evaluate **lexical BM25 ranking**. "
        "Embedding-based metrics (cosine groundedness, semantic reference similarity, and RAGAS) "
        "are intentionally **disabled (`N/A`)** here because PyTorch/SentenceTransformers are not loaded. "
        "See `README.md` for enabling semantic embeddings and RAGAS on Linux / Streamlit Cloud."
    )

    with st.expander("1. Evaluation Dataset (Upload CSV or Edit Inline)", expanded=st.session_state.eval_results_df is None):
        st.caption(
            "Required columns: `question`, `reference_answer`, `relevant_document`, `relevant_pages` "
            "(comma-separated page numbers like `1, 3`)."
        )
        col_dl, col_up = st.columns([1, 2])
        with col_dl:
            st.download_button(
                "📥 Download CSV Template",
                data=build_eval_template_csv(),
                file_name="documind_eval_template.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_up:
            uploaded_csv = st.file_uploader(
                "Upload Evaluation CSV",
                type=["csv"],
                label_visibility="collapsed",
            )
            if uploaded_csv is not None:
                try:
                    raw_df = pd.read_csv(uploaded_csv)
                    ok, msg, clean_df = validate_eval_dataframe(raw_df)
                    if ok and clean_df is not None:
                        st.session_state.eval_dataset_df = clean_df
                        st.success(f"Loaded {len(clean_df)} valid evaluation question(s).")
                    else:
                        st.error(f"Invalid CSV: {msg}")
                except Exception as exc:
                    st.error(f"Failed to read CSV safely: {exc}")

        st.markdown("**Active Evaluation Dataset:** (add, edit, or delete rows directly)")
        edited_df = st.data_editor(
            st.session_state.eval_dataset_df,
            num_rows="dynamic",
            width="stretch",
            column_config={
                "question": st.column_config.TextColumn("question", width="medium"),
                "reference_answer": st.column_config.TextColumn("reference_answer", width="medium"),
                "relevant_document": st.column_config.TextColumn("relevant_document", width="medium"),
                "relevant_pages": st.column_config.TextColumn("relevant_pages", help="e.g. 1 or 1, 2", width="small"),
            },
            key="eval_editor",
        )
        st.session_state.eval_dataset_df = edited_df

    st.markdown("### 2. Run Evaluation")
    mode_options = [
        "Retrieval-Only — BM25 Lexical (Fast, No LLM API Calls)",
        "Full RAG — BM25 + Groq + Custom LLM-as-Judge",
    ]
    c_mode, c_btn = st.columns([2.2, 1])
    with c_mode:
        eval_mode = st.selectbox(
            "Evaluation Mode",
            options=mode_options,
            help="Lexical IR metrics run locally; LLM-as-Judge uses Groq API without PyTorch/RAGAS.",
        )
    with c_btn:
        st.write("")
        st.write("")
        run_eval_clicked = st.button("▶️ Run Evaluation", type="primary", width="stretch")

    if run_eval_clicked:
        if not st.session_state.chunks or st.session_state.bm25_index is None:
            st.error("Upload and index PDFs in **Document Upload** before running evaluation.")
            return

        valid, msg, clean_eval_df = validate_eval_dataframe(st.session_state.eval_dataset_df)
        if not valid or clean_eval_df is None:
            st.error(f"Evaluation dataset error: {msg}")
            return

        needs_llm = eval_mode.startswith("Full RAG")
        if needs_llm and not cfg["api_key"]:
            st.error("Full RAG evaluation requires a configured GROQ_API_KEY.")
            return

        progress = st.progress(0, text="Running BM25 evaluation pipeline...")
        results_rows: List[Dict[str, Any]] = []
        n_q = len(clean_eval_df)

        for idx, row in clean_eval_df.iterrows():
            q = row["question"]
            ref_ans = row["reference_answer"]
            rel_doc = row["relevant_document"]
            rel_pages = parse_relevant_pages(row["relevant_pages"])
            progress.progress(idx / n_q, text=f"Evaluating question {idx + 1}/{n_q}...")

            retrieved, ret_ms = retrieve_top_k(
                query=q,
                bm25_index=st.session_state.bm25_index,
                chunks=st.session_state.chunks,
                tokenized_chunks=st.session_state.tokenized_chunks,
                top_k=cfg["top_k"],
                score_threshold=0.0,  # evaluate ranking over full top-K
                allowed_documents=cfg["selected_docs"] or None,
            )
            ir = compute_retrieval_metrics(retrieved, rel_doc, rel_pages, k=cfg["top_k"])
            retrieved_pages_str = ", ".join(f"{r['document']}:p{r['page']}" for r in retrieved)
            retrieved_contexts = [r["text"] for r in retrieved]
            top_bm25 = retrieved[0]["score"] if retrieved else 0.0

            gen_ms = 0.0
            generated_ans = ""
            faithfulness: Optional[float] = None
            answer_relevance: Optional[float] = None
            lexical_overlap: Optional[float] = None
            answer_ref_f1: Optional[float] = None
            judge_note = ""

            if needs_llm:
                passed = [r for r in retrieved if r["passes_threshold"] and r["score"] >= cfg["score_threshold"]]
                llm_out = generate_grounded_answer(
                    question=q,
                    context_chunks=passed if passed else [r for r in retrieved if r["score"] > 0],
                    api_key=cfg["api_key"],
                    model_name=cfg["model_name"],
                    temperature=0.0,
                )
                gen_ms = llm_out.get("generation_latency_ms", 0.0)
                if llm_out["success"] and llm_out["answer"]:
                    generated_ans = llm_out["answer"]
                    if not llm_out.get("skipped_llm"):
                        lex = compute_lexical_answer_metrics(generated_ans, retrieved_contexts, ref_ans)
                        lexical_overlap = lex["lexical_context_overlap"]
                        answer_ref_f1 = lex["answer_ref_token_f1"]

                        judged = custom_llm_judge(
                            question=q,
                            answer=generated_ans,
                            contexts=retrieved_contexts,
                            reference_answer=ref_ans,
                            api_key=cfg["api_key"],
                            model_name=cfg["model_name"],
                        )
                        faithfulness = judged["faithfulness"]
                        answer_relevance = judged["answer_relevance"]
                        judge_note = judged.get("judge_note") or ""
                    else:
                        judge_note = "Skipped LLM: no BM25 keyword match above threshold."
                else:
                    judge_note = llm_out.get("error") or "Generation failed"

            results_rows.append(
                {
                    "question": q,
                    "relevant_document": rel_doc or "(any)",
                    "relevant_pages": row["relevant_pages"],
                    "retrieved_pages": retrieved_pages_str,
                    "top_bm25_score": round(top_bm25, 4),
                    "precision_at_k": round(ir["precision_at_k"], 4),
                    "recall_at_k": round(ir["recall_at_k"], 4),
                    "mrr": round(ir["mrr"], 4),
                    "context_precision": round(ir["context_precision"], 4),
                    "context_recall": round(ir["context_recall"], 4),
                    "faithfulness": round(faithfulness, 4) if faithfulness is not None else np.nan,
                    "answer_relevance": round(answer_relevance, 4) if answer_relevance is not None else np.nan,
                    "lexical_context_overlap": round(lexical_overlap, 4) if lexical_overlap is not None else np.nan,
                    "answer_ref_token_f1": round(answer_ref_f1, 4) if answer_ref_f1 is not None else np.nan,
                    "retrieval_ms": round(ret_ms, 2),
                    "generation_ms": round(gen_ms, 2),
                    "total_ms": round(ret_ms + gen_ms, 2),
                    "generated_answer": generated_ans,
                    "reference_answer": ref_ans,
                    "notes": judge_note,
                }
            )

        eval_df = pd.DataFrame(results_rows)
        if needs_llm:
            evaluator_label = "BM25 IR Metrics + Lexical Overlap + Custom LLM-as-Judge (Groq)"
            status_note = (
                "LLM-as-Judge scores are estimates requiring human verification. "
                "Lexical Overlap / Token F1 measure exact word overlap — NOT embedding similarity."
            )
        else:
            evaluator_label = "BM25 Lexical IR Metrics (deterministic, no LLM)"
            status_note = "Embedding similarity and RAGAS metrics are intentionally N/A in Windows BM25 mode."

        progress.progress(1.0, text="Evaluation complete!")
        st.session_state.eval_results_df = eval_df
        st.session_state.eval_evaluator_label = evaluator_label
        st.session_state.eval_status_note = status_note

        avg_pdf_time_s = (
            float(np.mean([m["processing_time_s"] for m in st.session_state.documents.values()]))
            if st.session_state.documents
            else 0.0
        )
        run_summary = {
            "Run": f"#{len(st.session_state.eval_history) + 1} ({datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC)",
            "Backend": "BM25Okapi",
            "Config": f"cs={st.session_state.chunk_size_active}, ov={st.session_state.chunk_overlap_active}, K={cfg['top_k']}",
            "Model": cfg["model_name"] if needs_llm else "None (retrieval-only)",
            "Questions": int(len(eval_df)),
            "Precision@K": float(eval_df["precision_at_k"].mean()),
            "Recall@K": float(eval_df["recall_at_k"].mean()),
            "MRR": float(eval_df["mrr"].mean()),
            "Context Precision": float(eval_df["context_precision"].mean()),
            "Faithfulness*": float(eval_df["faithfulness"].dropna().mean()) if eval_df["faithfulness"].notna().any() else np.nan,
            "Answer Relevance*": float(eval_df["answer_relevance"].dropna().mean()) if eval_df["answer_relevance"].notna().any() else np.nan,
            "Lexical Overlap": float(eval_df["lexical_context_overlap"].dropna().mean()) if eval_df["lexical_context_overlap"].notna().any() else np.nan,
            "Avg Retrieval (ms)": float(eval_df["retrieval_ms"].mean()),
            "Avg Generation (ms)": float(eval_df["generation_ms"].mean()),
            "Avg Total (ms)": float(eval_df["total_ms"].mean()),
            "Avg PDF Proc (s)": avg_pdf_time_s,
        }
        st.session_state.eval_history.append(run_summary)

    eval_df = st.session_state.eval_results_df
    if eval_df is None or eval_df.empty:
        st.info(
            "📊 **No evaluation results yet.** Add or upload at least one question with "
            "`relevant_pages` above, then click **Run Evaluation** to populate real metrics and charts."
        )
        return

    st.divider()
    st.markdown(f"### 3. Evaluation Results — *{st.session_state.eval_evaluator_label}*")
    if st.session_state.eval_status_note:
        st.caption(f"ℹ️ {st.session_state.eval_status_note}")

    r1, r2, r3, r4, r5 = st.columns(5)
    with r1:
        metric_card("Precision@K", f"{eval_df['precision_at_k'].mean():.3f}", "BM25 chunk-level")
    with r2:
        metric_card("Recall@K", f"{eval_df['recall_at_k'].mean():.3f}", "BM25 page-level")
    with r3:
        metric_card("MRR", f"{eval_df['mrr'].mean():.3f}", "First relevant rank")
    with r4:
        metric_card("Context Precision", f"{eval_df['context_precision'].mean():.3f}", "Rank-sensitive AP")
    with r5:
        metric_card("Context Recall", f"{eval_df['context_recall'].mean():.3f}", "Page coverage")

    total_pdf_s = sum(m["processing_time_s"] for m in st.session_state.documents.values())
    g1, g2, g3, g4, g5 = st.columns(5)
    with g1:
        val = f"{eval_df['faithfulness'].dropna().mean():.3f}" if eval_df["faithfulness"].notna().any() else "N/A"
        metric_card("Faithfulness*", val, "LLM judge estimate")
    with g2:
        val = f"{eval_df['answer_relevance'].dropna().mean():.3f}" if eval_df["answer_relevance"].notna().any() else "N/A"
        metric_card("Answer Relevance*", val, "LLM judge estimate")
    with g3:
        val = f"{eval_df['lexical_context_overlap'].dropna().mean():.3f}" if eval_df["lexical_context_overlap"].notna().any() else "N/A"
        metric_card("Lexical Overlap", val, "Exact token overlap")
    with g4:
        metric_card("Avg Response", f"{eval_df['total_ms'].mean():.0f} ms", f"Ret {eval_df['retrieval_ms'].mean():.1f} | Gen {eval_df['generation_ms'].mean():.0f}")
    with g5:
        metric_card("Evaluated Qs", str(len(eval_df)), f"PDF proc: {total_pdf_s:.2f}s")

    st.caption(
        "*LLM-based quality scores (Faithfulness, Answer Relevance) are automated estimates requiring human verification. "
        "**Lexical Overlap** and **Token F1** measure word overlap only — **Semantic Embedding Similarity / RAGAS = N/A (BM25 mode).**"
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        ret_summary = pd.DataFrame(
            {
                "Metric": ["Precision@K", "Recall@K", "MRR", "Context Precision", "Context Recall"],
                "Score": [
                    float(eval_df["precision_at_k"].mean()),
                    float(eval_df["recall_at_k"].mean()),
                    float(eval_df["mrr"].mean()),
                    float(eval_df["context_precision"].mean()),
                    float(eval_df["context_recall"].mean()),
                ],
            }
        )
        fig_ret = px.bar(
            ret_summary,
            x="Metric",
            y="Score",
            text_auto=".3f",
            title="Average BM25 Lexical Retrieval Metrics",
            color_discrete_sequence=["#2563EB"],
        )
        fig_ret.update_layout(yaxis_range=[0, 1.08], height=330, margin=dict(l=10, r=10, t=45, b=20))
        st.plotly_chart(fig_ret, width="stretch")

    with ch2:
        gen_items = []
        for col_name, display_name in [
            ("faithfulness", "Faithfulness (LLM*)"),
            ("answer_relevance", "Answer Relevance (LLM*)"),
            ("lexical_context_overlap", "Lexical Overlap"),
            ("answer_ref_token_f1", "Token F1 (vs ref)"),
        ]:
            if col_name in eval_df.columns and eval_df[col_name].notna().any():
                gen_items.append({"Metric": display_name, "Score": float(eval_df[col_name].dropna().mean())})

        if gen_items:
            gen_df = pd.DataFrame(gen_items)
            fig_gen = px.bar(
                gen_df,
                x="Metric",
                y="Score",
                text_auto=".3f",
                title="LLM-as-Judge & Lexical Answer Quality",
                color_discrete_sequence=["#0D9488"],
            )
            fig_gen.update_layout(yaxis_range=[0, 1.08], height=330, margin=dict(l=10, r=10, t=45, b=20))
            st.plotly_chart(fig_gen, width="stretch")
        else:
            st.info("Run **Full RAG — BM25 + Groq + Custom LLM-as-Judge** mode to populate generation quality charts.")

    lat_df = pd.DataFrame(
        {
            "Question": [f"Q{i+1}" for i in range(len(eval_df))],
            "Retrieval (ms)": eval_df["retrieval_ms"],
            "Generation (ms)": eval_df["generation_ms"],
        }
    )
    fig_lat = go.Figure(
        data=[
            go.Bar(name="BM25 Retrieval (ms)", x=lat_df["Question"], y=lat_df["Retrieval (ms)"], marker_color="#2563EB"),
            go.Bar(name="Groq Generation (ms)", x=lat_df["Question"], y=lat_df["Generation (ms)"], marker_color="#F59E0B"),
        ]
    )
    fig_lat.update_layout(
        barmode="stack",
        title="Per-Question Latency Breakdown (ms)",
        yaxis_title="Milliseconds",
        height=300,
        margin=dict(l=10, r=10, t=45, b=20),
    )
    st.plotly_chart(fig_lat, width="stretch")

    st.markdown("### Question-Wise Evaluation Results")
    st.dataframe(eval_df, width="stretch", hide_index=True)

    csv_export = eval_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📤 Export Evaluation Results to CSV",
        data=csv_export,
        file_name=f"documind_bm25_eval_results_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )

    if len(st.session_state.eval_history) > 0:
        st.markdown("### Evaluation Run History & Configuration Comparison")
        hist_df = pd.DataFrame(st.session_state.eval_history)
        st.dataframe(hist_df, width="stretch", hide_index=True)

        if len(hist_df) >= 2:
            melted = hist_df.melt(
                id_vars=["Run", "Config"],
                value_vars=["Precision@K", "Recall@K", "MRR", "Context Precision"],
                var_name="Metric",
                value_name="Score",
            )
            fig_cmp = px.bar(
                melted,
                x="Run",
                y="Score",
                color="Metric",
                barmode="group",
                hover_data=["Config"],
                title="BM25 Retrieval Quality Across Evaluation Runs",
            )
            fig_cmp.update_layout(yaxis_range=[0, 1.08], height=330, margin=dict(l=10, r=10, t=45, b=20))
            st.plotly_chart(fig_cmp, width="stretch")


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title=f"{APP_TITLE} — PDF RAG (BM25) & Evaluation",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    inject_custom_css()
    cfg = render_sidebar()

    tab_overview, tab_upload, tab_chat, tab_explorer, tab_eval = st.tabs(
        [
            "🏠 Overview",
            "📤 Document Upload",
            "💬 Chat Assistant",
            "🔎 Context Explorer",
            "📊 Evaluation Dashboard",
        ]
    )

    with tab_overview:
        render_overview_tab(cfg)
    with tab_upload:
        render_upload_tab(cfg)
    with tab_chat:
        render_chat_tab(cfg)
    with tab_explorer:
        render_explorer_tab(cfg)
    with tab_eval:
        render_evaluation_tab(cfg)


if __name__ == "__main__":
    main()
