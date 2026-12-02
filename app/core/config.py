"""Central configuration for the local PDF RAG chatbot.

Every value can be overridden with an environment variable so experiments
don't require code edits (e.g. ``set RAG_CHUNK_SIZE=1000`` on Windows).
"""

import os
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc


# --- Paths -----------------------------------------------------------------
# q2_rag_chatbot/ (two levels above app/core/)
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = Path(os.getenv("RAG_UPLOAD_DIR", DATA_DIR / "uploads"))
FAISS_INDEX_DIR = Path(os.getenv("RAG_FAISS_INDEX_DIR", DATA_DIR / "faiss_index"))
# Name LangChain uses for <name>.faiss / <name>.pkl inside FAISS_INDEX_DIR
FAISS_INDEX_NAME = os.getenv("RAG_FAISS_INDEX_NAME", "index")
MANIFEST_FILENAME = "manifest.json"

# --- Ollama (local only) ---------------------------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "nomic-embed-text")
# Seconds to wait for Ollama's health/model check
OLLAMA_TIMEOUT = _env_int("RAG_OLLAMA_TIMEOUT", 10)
# Number of chunks sent to Ollama per embedding request
EMBEDDING_BATCH_SIZE = _env_int("RAG_EMBEDDING_BATCH_SIZE", 32)

# --- Chunking --------------------------------------------------------------
CHUNK_SIZE = _env_int("RAG_CHUNK_SIZE", 800)
CHUNK_OVERLAP = _env_int("RAG_CHUNK_OVERLAP", 150)
# Pages with fewer extractable characters than this are treated as having no
# text (typical of scanned/image-only pages).
MIN_PAGE_TEXT_CHARS = _env_int("RAG_MIN_PAGE_TEXT_CHARS", 20)

# --- Retrieval -------------------------------------------------------------
RETRIEVAL_K = _env_int("RAG_RETRIEVAL_K", 5)

# --- Answer generation (local Ollama LLM) ----------------------------------
# Qwen3 4B instruct (non-thinking) answers directly; the plain qwen3:4b tag is a
# thinking model that reasons for minutes on CPU before answering.
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
# Only sent to Ollama when set ("true"/"false"), for thinking-capable models.
_reasoning = os.getenv("RAG_LLM_REASONING", "").strip().lower()
LLM_REASONING = None if _reasoning == "" else _reasoning in ("1", "true", "yes")
# Upper bound on generated tokens so a rambling answer can't run for minutes.
LLM_MAX_TOKENS = _env_int("RAG_LLM_MAX_TOKENS", 400)
# Low temperature for factual, evidence-based answers; 0 for query rewriting.
LLM_TEMPERATURE = _env_float("RAG_LLM_TEMPERATURE", 0.1)
REWRITE_TEMPERATURE = _env_float("RAG_REWRITE_TEMPERATURE", 0.0)
# Context window passed to Ollama; 5 chunks x 800 chars + prompt fits easily.
LLM_NUM_CTX = _env_int("RAG_LLM_NUM_CTX", 4096)
# Seconds to wait for a generation request (generous: CPU-only machines are slow)
LLM_TIMEOUT = _env_int("RAG_LLM_TIMEOUT", 240)
# Number of recent user/assistant turns (pairs) kept for query rewriting and answering
MAX_HISTORY_TURNS = _env_int("RAG_MAX_HISTORY_TURNS", 1)
# Max characters of each past message passed to the model
MAX_HISTORY_MESSAGE_CHARS = _env_int("RAG_MAX_HISTORY_MESSAGE_CHARS", 600)

# Chunks whose distance is within this margin of the best hit are returned as citations
CITATION_SCORE_MARGIN = _env_float("RAG_CITATION_SCORE_MARGIN", 0.15)

# --- API -------------------------------------------------------------------
API_HOST = os.getenv("RAG_API_HOST", "127.0.0.1")
API_PORT = _env_int("RAG_API_PORT", 8000)
MAX_UPLOAD_MB = _env_int("RAG_MAX_UPLOAD_MB", 25)
# File types accepted for ingestion
SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")
# Where the landing page's "Open chat" button points
CHAT_UI_URL = os.getenv("RAG_CHAT_UI_URL", "http://localhost:8001")


if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be positive")
if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
if RETRIEVAL_K <= 0:
    raise ValueError("RETRIEVAL_K must be positive")
if EMBEDDING_BATCH_SIZE <= 0:
    raise ValueError("EMBEDDING_BATCH_SIZE must be positive")
if MAX_HISTORY_TURNS < 0:
    raise ValueError("MAX_HISTORY_TURNS must be >= 0")
