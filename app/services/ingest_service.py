"""Document ingestion: validate -> extract pages -> chunk -> embed -> FAISS.

Supports PDF (page-aware) plus DOCX, TXT and Markdown (treated as one page).

CLI usage (from q2_rag_chatbot/):
    python -m app.services.ingest_service path/to/file.pdf [--rebuild]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core import config
from app.services import vector_store


class PDFValidationError(ValueError):
    """The path is missing, not a PDF, unreadable or corrupt."""


class EmptyPDFError(ValueError):
    """The PDF has no pages or produced no usable text chunks."""


class ScannedPDFError(EmptyPDFError):
    """The PDF has pages but no extractable text (likely scanned images)."""


# Format-neutral names for callers handling any supported document type.
DocumentValidationError = PDFValidationError
EmptyDocumentError = EmptyPDFError


@dataclass
class IngestResult:
    doc_id: str
    source: str
    source_name: str
    total_pages: int
    pages_with_text: int
    skipped_pages: list[int] = field(default_factory=list)
    chunks: int = 0
    total_vectors: int = 0
    index_dir: str = ""


def validate_pdf(path: str | Path) -> Path:
    """Check the path exists and looks like a readable PDF. Returns the resolved path."""
    if not path or not str(path).strip():
        raise PDFValidationError("No PDF path given.")
    pdf_path = Path(path).expanduser().resolve()
    if not pdf_path.exists():
        raise PDFValidationError(f"File not found: {pdf_path}")
    if not pdf_path.is_file():
        raise PDFValidationError(f"Not a file: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise PDFValidationError(f"Expected a .pdf file, got '{pdf_path.suffix or 'no extension'}': {pdf_path}")
    if pdf_path.stat().st_size == 0:
        raise EmptyPDFError(f"PDF is empty (0 bytes): {pdf_path}")
    try:
        with pdf_path.open("rb") as fh:
            header = fh.read(1024)
    except OSError as exc:
        raise PDFValidationError(f"Cannot read {pdf_path}: {exc}") from exc
    if b"%PDF-" not in header:
        raise PDFValidationError(f"File does not have a PDF header (corrupt or not a PDF): {pdf_path}")
    return pdf_path


def validate_document(path: str | Path) -> Path:
    """Validate any supported file type. Returns the resolved path."""
    if not path or not str(path).strip():
        raise DocumentValidationError("No file path given.")
    doc_path = Path(path).expanduser().resolve()
    suffix = doc_path.suffix.lower()
    if suffix not in config.SUPPORTED_EXTENSIONS:
        allowed = ", ".join(config.SUPPORTED_EXTENSIONS)
        raise DocumentValidationError(
            f"Unsupported file type '{suffix or 'no extension'}'. Supported: {allowed}."
        )
    if suffix == ".pdf":
        return validate_pdf(doc_path)
    if not doc_path.is_file():
        raise DocumentValidationError(f"File not found: {doc_path}")
    if doc_path.stat().st_size == 0:
        raise EmptyDocumentError(f"File is empty (0 bytes): {doc_path.name}")
    return doc_path


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pdf_pages(pdf_path: Path, doc_id: str) -> tuple[list[Document], list[int], int]:
    """Extract one Document per page with normalized metadata.

    Returns (pages_with_text, skipped_page_numbers, total_pages). Page numbers
    in metadata are 1-based.
    """
    try:
        raw_pages = PyPDFLoader(str(pdf_path)).load()
    except Exception as exc:
        raise PDFValidationError(
            f"Could not parse PDF {pdf_path.name} (corrupt or password-protected?): {exc}"
        ) from exc

    total = len(raw_pages)
    if total == 0:
        raise EmptyPDFError(f"PDF has no pages: {pdf_path.name}")

    kept: list[Document] = []
    skipped: list[int] = []
    for i, page in enumerate(raw_pages):
        page_number = int(page.metadata.get("page", i)) + 1  # PyPDFLoader is 0-based
        text = (page.page_content or "").strip()
        if len(text) < config.MIN_PAGE_TEXT_CHARS:
            skipped.append(page_number)
            continue
        kept.append(Document(
            page_content=text,
            metadata={
                "doc_id": doc_id,
                "source": str(pdf_path),
                "source_name": pdf_path.name,
                "page": page_number,
                "page_label": str(page.metadata.get("page_label", page_number)),
                "total_pages": total,
                "file_type": "pdf",
            },
        ))

    if not kept:
        raise ScannedPDFError(
            f"No extractable text found in {pdf_path.name} ({total} page(s)). "
            "It is probably a scanned/image-only PDF; run OCR on it first."
        )
    return kept, skipped, total


def load_text_document(doc_path: Path, doc_id: str) -> tuple[list[Document], list[int], int]:
    """Extract DOCX/TXT/MD text as a single page (these formats have no fixed pages)."""
    suffix = doc_path.suffix.lower()
    try:
        if suffix == ".docx":
            import docx2txt  # local import: only needed for Word files

            text = docx2txt.process(str(doc_path)) or ""
        else:
            text = doc_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        raise DocumentValidationError(
            f"Could not read {doc_path.name} (corrupt or not a valid {suffix} file?): {exc}"
        ) from exc

    text = text.strip()
    if len(text) < config.MIN_PAGE_TEXT_CHARS:
        raise EmptyDocumentError(f"No usable text found in {doc_path.name}.")
    page = Document(
        page_content=text,
        metadata={
            "doc_id": doc_id,
            "source": str(doc_path),
            "source_name": doc_path.name,
            "page": 1,
            "page_label": "1",
            "total_pages": 1,
            "file_type": suffix.lstrip("."),
        },
    )
    return [page], [], 1


def load_document_pages(doc_path: Path, doc_id: str) -> tuple[list[Document], list[int], int]:
    if doc_path.suffix.lower() == ".pdf":
        return load_pdf_pages(doc_path, doc_id)
    return load_text_document(doc_path, doc_id)


def split_pages(pages: list[Document], doc_id: str) -> tuple[list[Document], list[str]]:
    """Chunk pages and assign stable ids. Chunks never span pages, so each keeps its page number."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks: list[Document] = []
    ids: list[str] = []
    for chunk in splitter.split_documents(pages):
        text = chunk.page_content.strip()
        if not text:
            continue
        chunk_id = f"{doc_id}-{len(chunks):05d}"
        chunk.page_content = text
        chunk.metadata["chunk_index"] = len(chunks)
        chunk.metadata["chunk_id"] = chunk_id
        chunks.append(chunk)
        ids.append(chunk_id)

    if not chunks:
        raise EmptyPDFError("Text extraction produced no non-empty chunks.")
    return chunks, ids


def ingest_document(
    path: str | Path,
    index_dir: Path = config.FAISS_INDEX_DIR,
    append: bool = True,
) -> IngestResult:
    """Ingest one PDF/DOCX/TXT/MD file into the FAISS index under ``index_dir``.

    ``append=True`` adds to the existing index (re-ingesting the same file
    replaces its old chunks); ``append=False`` rebuilds the index from scratch.
    """
    pdf_path = validate_document(path)
    # Fail fast with a clear message before doing any heavy work.
    vector_store.check_embedding_model()

    doc_id = _file_sha256(pdf_path)[:16]
    pages, skipped, total = load_document_pages(pdf_path, doc_id)
    chunks, ids = split_pages(pages, doc_id)

    record = {
        "doc_id": doc_id,
        "source": str(pdf_path),
        "source_name": pdf_path.name,
        "file_type": pdf_path.suffix.lower().lstrip("."),
        "total_pages": total,
        "pages_with_text": len(pages),
        "skipped_pages": skipped,
        "chunks": len(chunks),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }
    total_vectors = vector_store.add_documents(chunks, ids, record, index_dir=index_dir, append=append)

    return IngestResult(
        doc_id=doc_id,
        source=str(pdf_path),
        source_name=pdf_path.name,
        total_pages=total,
        pages_with_text=len(pages),
        skipped_pages=skipped,
        chunks=len(chunks),
        total_vectors=total_vectors,
        index_dir=str(index_dir),
    )


# Phase 1 name, kept for existing callers and tests.
ingest_pdf = ingest_document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest a document into the local FAISS index.")
    parser.add_argument("pdf", help="Path to a PDF, DOCX, TXT or MD file")
    parser.add_argument("--rebuild", action="store_true", help="Discard the existing index first")
    args = parser.parse_args(argv)
    try:
        result = ingest_document(args.pdf, append=not args.rebuild)
    except (PDFValidationError, EmptyPDFError, vector_store.EmbeddingModelError,
            vector_store.VectorStoreError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Ingested {result.source_name}: {result.chunks} chunks from "
        f"{result.pages_with_text}/{result.total_pages} pages "
        f"(skipped pages without text: {result.skipped_pages or 'none'}). "
        f"Index now holds {result.total_vectors} vectors in {result.index_dir}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
