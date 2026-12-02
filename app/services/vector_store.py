"""Embedding generation (local Ollama) and FAISS vector storage/retrieval."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from app.core import config
from app.core.llm import OllamaError, ensure_ollama_model


class EmbeddingModelError(OllamaError):
    """Ollama is unreachable, the model is missing, or an embedding request failed."""


class VectorStoreError(RuntimeError):
    """The FAISS index is missing, corrupt or incompatible."""


class NoIndexError(VectorStoreError):
    """No document has been indexed yet."""


# --- Ollama / embeddings ---------------------------------------------------

def check_embedding_model(
    model: str = config.EMBEDDING_MODEL,
    base_url: str = config.OLLAMA_BASE_URL,
) -> int:
    """Verify Ollama is running and ``model`` can produce embeddings.

    Returns the embedding dimension. Raises EmbeddingModelError with an
    actionable message otherwise.
    """
    ensure_ollama_model(model, base_url, error_cls=EmbeddingModelError)

    # Probe once so a non-embedding model or a broken install fails early.
    vector = _embed_with_errors(get_embeddings(model, base_url).embed_query, "health check")
    if not vector:
        raise EmbeddingModelError(f"Model '{model}' returned an empty embedding.")
    return len(vector)


def get_embeddings(
    model: str = config.EMBEDDING_MODEL,
    base_url: str = config.OLLAMA_BASE_URL,
) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=model, base_url=base_url)


def _embed_with_errors(fn, arg):
    try:
        return fn(arg)
    except Exception as exc:  # httpx/ollama raise a variety of error types
        raise EmbeddingModelError(
            f"Embedding request to Ollama failed ({type(exc).__name__}: {exc}). "
            f"Check that Ollama is running and '{config.EMBEDDING_MODEL}' is installed."
        ) from exc


def embed_texts(texts: list[str], embeddings: OllamaEmbeddings) -> list[list[float]]:
    """Embed ``texts`` in batches, validating every returned vector."""
    vectors: list[list[float]] = []
    size = config.EMBEDDING_BATCH_SIZE
    for start in range(0, len(texts), size):
        batch = texts[start:start + size]
        result = _embed_with_errors(embeddings.embed_documents, batch)
        if len(result) != len(batch):
            raise EmbeddingModelError(
                f"Ollama returned {len(result)} embeddings for {len(batch)} chunks."
            )
        vectors.extend(result)

    dims = {len(v) for v in vectors}
    if 0 in dims or len(dims) > 1:
        raise EmbeddingModelError(f"Inconsistent or empty embedding dimensions: {sorted(dims)}")
    return vectors


# --- FAISS index -----------------------------------------------------------

def _index_files(index_dir: Path) -> tuple[Path, Path]:
    return (
        index_dir / f"{config.FAISS_INDEX_NAME}.faiss",
        index_dir / f"{config.FAISS_INDEX_NAME}.pkl",
    )


def index_exists(index_dir: Path = config.FAISS_INDEX_DIR) -> bool:
    return all(p.exists() for p in _index_files(Path(index_dir)))


def read_manifest(index_dir: Path = config.FAISS_INDEX_DIR) -> dict[str, Any]:
    path = Path(index_dir) / config.MANIFEST_FILENAME
    if not path.exists():
        return {"documents": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise VectorStoreError(f"Index manifest {path} is corrupt: {exc}") from exc


def _write_manifest(index_dir: Path, manifest: dict[str, Any]) -> None:
    path = index_dir / config.MANIFEST_FILENAME
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_index(
    index_dir: Path = config.FAISS_INDEX_DIR,
    embeddings: OllamaEmbeddings | None = None,
) -> FAISS:
    """Load the saved FAISS index from disk."""
    index_dir = Path(index_dir)
    if not index_exists(index_dir):
        raise NoIndexError(
            f"No FAISS index found in {index_dir}. Ingest a PDF first."
        )

    manifest = read_manifest(index_dir)
    saved_model = manifest.get("embedding_model")
    if saved_model and saved_model != config.EMBEDDING_MODEL:
        raise VectorStoreError(
            f"Index was built with '{saved_model}' but config uses "
            f"'{config.EMBEDDING_MODEL}'. Re-ingest your PDFs or change the config."
        )

    try:
        # The pickle is produced by this app, so deserializing it is safe.
        return FAISS.load_local(
            str(index_dir),
            embeddings or get_embeddings(),
            index_name=config.FAISS_INDEX_NAME,
            allow_dangerous_deserialization=True,
        )
    except Exception as exc:
        raise VectorStoreError(f"Failed to load FAISS index from {index_dir}: {exc}") from exc


# The API serves requests from several threads: one writer at a time, and a
# loaded index is reused until the files on disk change.
_write_lock = threading.Lock()
_cache_lock = threading.Lock()
_cache: dict[str, Any] = {"key": None, "store": None}


def get_cached_store(index_dir: Path = config.FAISS_INDEX_DIR) -> FAISS:
    """Return the on-disk index, loading it only when it changed since last call."""
    index_dir = Path(index_dir)
    if not index_exists(index_dir):
        raise NoIndexError(
            "No documents have been indexed yet. Upload a PDF first "
            "(POST /documents/upload)."
        )
    faiss_file, pkl_file = _index_files(index_dir)
    key = (str(index_dir), faiss_file.stat().st_mtime_ns, pkl_file.stat().st_mtime_ns)
    with _cache_lock:
        if _cache["key"] != key:
            _cache["store"] = load_index(index_dir)
            _cache["key"] = key
        return _cache["store"]


def add_documents(
    chunks: list[Document],
    ids: list[str],
    doc_record: dict[str, Any],
    index_dir: Path = config.FAISS_INDEX_DIR,
    append: bool = True,
) -> int:
    """Embed ``chunks`` and save them to the FAISS index.

    With ``append=True`` the chunks are merged into any existing index, and
    chunks previously ingested from the same file (same ``doc_record['doc_id']``)
    are replaced. With ``append=False`` the index is rebuilt from scratch.
    Returns the total number of vectors in the saved index.
    """
    if not chunks:
        raise VectorStoreError("No chunks to index.")
    if len(chunks) != len(ids):
        raise VectorStoreError("chunks and ids must have the same length.")

    index_dir = Path(index_dir)
    embeddings = get_embeddings()
    texts = [c.page_content for c in chunks]
    # Embed before touching the existing index so a failure leaves it intact.
    vectors = embed_texts(texts, embeddings)
    pairs = list(zip(texts, vectors))
    metadatas = [c.metadata for c in chunks]

    with _write_lock:
        return _save_chunks(pairs, metadatas, ids, embeddings, doc_record, index_dir, append)


def _save_chunks(pairs, metadatas, ids, embeddings, doc_record, index_dir: Path, append: bool) -> int:
    vectors = [v for _, v in pairs]
    manifest = read_manifest(index_dir) if append else {"documents": {}}
    store: FAISS | None = None
    if append and index_exists(index_dir):
        store = load_index(index_dir, embeddings)
        if store.index.d != len(vectors[0]):
            raise VectorStoreError(
                f"Existing index has dimension {store.index.d} but new embeddings "
                f"have {len(vectors[0])}. Rebuild the index with append=False."
            )
        doc_id = doc_record["doc_id"]
        stale = [
            sid for sid in store.index_to_docstore_id.values()
            if sid.startswith(f"{doc_id}-")
        ]
        if stale:
            store.delete(stale)

    if store is None:
        store = FAISS.from_embeddings(pairs, embeddings, metadatas=metadatas, ids=ids)
    else:
        store.add_embeddings(pairs, metadatas=metadatas, ids=ids)

    index_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(index_dir), index_name=config.FAISS_INDEX_NAME)

    manifest.update(
        embedding_model=config.EMBEDDING_MODEL,
        embedding_dim=store.index.d,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        total_vectors=store.index.ntotal,
        updated_at=datetime.now(timezone.utc).isoformat(),
    )
    manifest.setdefault("documents", {})[doc_record["doc_id"]] = doc_record
    _write_manifest(index_dir, manifest)
    return store.index.ntotal


def retrieve(
    query: str,
    k: int = config.RETRIEVAL_K,
    store: FAISS | None = None,
    index_dir: Path = config.FAISS_INDEX_DIR,
) -> list[dict[str, Any]]:
    """Return the top-``k`` chunks for ``query`` with source/page metadata.

    ``score`` is the FAISS L2 distance: lower means more similar.
    """
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")
    if store is None:
        store = get_cached_store(index_dir)

    try:
        hits = store.similarity_search_with_score(query.strip(), k=k)
    except Exception as exc:
        raise EmbeddingModelError(f"Failed to embed query via Ollama: {exc}") from exc

    results = []
    for rank, (doc, score) in enumerate(hits, start=1):
        meta = doc.metadata
        results.append({
            "rank": rank,
            "score": float(score),
            "content": doc.page_content,
            "source": meta.get("source"),
            "source_name": meta.get("source_name"),
            "page": meta.get("page"),
            "page_label": meta.get("page_label"),
            "file_type": meta.get("file_type", "pdf"),
            "chunk_id": meta.get("chunk_id"),
            "metadata": meta,
        })
    return results
