"""Document upload and listing endpoints."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.core import config
from app.core.llm import OllamaError
from app.schemas.chat import DocumentInfo, ErrorResponse, UploadResponse
from app.services import vector_store
from app.services.ingest_service import (
    DocumentValidationError,
    EmptyDocumentError,
    ingest_document,
)

router = APIRouter(prefix="/documents", tags=["documents"])

_ERRORS = {
    400: {"model": ErrorResponse, "description": "Invalid, unsupported or unreadable file"},
    413: {"model": ErrorResponse, "description": "File too large"},
    422: {"model": ErrorResponse, "description": "File has no extractable text"},
    503: {"model": ErrorResponse, "description": "Ollama unavailable or model missing"},
}


def _safe_filename(name: str, suffix: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^A-Za-z0-9._ -]", "_", stem).strip(" .") or "document"
    return f"{stem[:100]}{suffix}"


def _unique_path(directory: Path, filename: str) -> Path:
    target = directory / filename
    if not target.exists():
        return target
    return directory / f"{target.stem}_{uuid.uuid4().hex[:8]}{target.suffix}"


@router.post("/upload", response_model=UploadResponse, responses=_ERRORS,
             summary="Upload a document (PDF, DOCX, TXT, MD) and index it")
def upload_document(
    file: UploadFile = File(..., description="A PDF, DOCX, TXT or MD file"),
) -> UploadResponse:
    # Sync endpoint: FastAPI runs it in a worker thread, so slow embedding
    # doesn't block other requests.
    if not file.filename:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "No file was uploaded.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in config.SUPPORTED_EXTENSIONS:
        allowed = ", ".join(config.SUPPORTED_EXTENSIONS)
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            f"'{file.filename}' is not supported. Allowed types: {allowed}.")

    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"File exceeds the {config.MAX_UPLOAD_MB} MB limit.")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The uploaded file is empty (0 bytes).")
    if suffix == ".pdf" and b"%PDF-" not in data[:1024]:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            "The uploaded file is not a valid PDF (missing PDF header).")
    if suffix == ".docx" and not data.startswith(b"PK"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            "The uploaded file is not a valid Word .docx document.")

    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = _unique_path(config.UPLOAD_DIR, _safe_filename(file.filename, suffix))
    saved_path.write_bytes(data)

    try:
        result = ingest_document(saved_path)
    except (DocumentValidationError, EmptyDocumentError, OllamaError,
            vector_store.VectorStoreError) as exc:
        saved_path.unlink(missing_ok=True)  # don't keep files that weren't indexed
        if isinstance(exc, OllamaError):
            code = status.HTTP_503_SERVICE_UNAVAILABLE
        elif isinstance(exc, EmptyDocumentError):
            code = status.HTTP_422_UNPROCESSABLE_ENTITY
        elif isinstance(exc, vector_store.VectorStoreError):
            code = status.HTTP_500_INTERNAL_SERVER_ERROR
        else:
            code = status.HTTP_400_BAD_REQUEST
        raise HTTPException(code, str(exc)) from exc

    return UploadResponse(
        message=f"'{file.filename}' was indexed successfully.",
        document_name=result.source_name,
        doc_id=result.doc_id,
        file_type=suffix.lstrip("."),
        total_pages=result.total_pages,
        pages_with_text=result.pages_with_text,
        skipped_pages=result.skipped_pages,
        indexed_chunks=result.chunks,
        total_vectors_in_index=result.total_vectors,
    )


@router.get("", response_model=list[DocumentInfo], summary="List indexed documents")
def list_documents() -> list[DocumentInfo]:
    docs = vector_store.read_manifest().get("documents", {})
    return [
        DocumentInfo(
            doc_id=d["doc_id"],
            source_name=d["source_name"],
            file_type=d.get("file_type") or Path(d["source_name"]).suffix.lstrip(".") or "pdf",
            total_pages=d["total_pages"],
            chunks=d["chunks"],
            ingested_at=d["ingested_at"],
        )
        for d in sorted(docs.values(), key=lambda d: d["ingested_at"], reverse=True)
    ]
