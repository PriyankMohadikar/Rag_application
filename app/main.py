"""FastAPI application entry point.

- Landing page (upload queue + document library): /
- Swagger UI: /docs
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.core import config
from app.core.llm import OllamaError, list_ollama_models, model_installed
from app.routers import chat, documents
from app.services import vector_store

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(
    title="Folio: Local Document RAG",
    description=(
        "Upload PDF, DOCX, TXT or MD files and ask questions answered only from their content, "
        f"using local Ollama models ({config.EMBEDDING_MODEL} for embeddings, "
        f"{config.LLM_MODEL} for answers)."
    ),
    version="0.3.0",
)
app.include_router(documents.router)
app.include_router(chat.router)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/", include_in_schema=False)
def landing_page() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health", tags=["health"], summary="Check Ollama, models and index status")
def health() -> dict:
    try:
        installed = list_ollama_models()
        ollama = {
            "reachable": True,
            "embedding_model": config.EMBEDDING_MODEL,
            "embedding_model_installed": model_installed(config.EMBEDDING_MODEL, installed),
            "llm_model": config.LLM_MODEL,
            "llm_model_installed": model_installed(config.LLM_MODEL, installed),
        }
    except OllamaError as exc:
        ollama = {"reachable": False, "error": str(exc),
                  "embedding_model": config.EMBEDDING_MODEL, "llm_model": config.LLM_MODEL}
    manifest = vector_store.read_manifest()
    return {
        "ollama": ollama,
        "index_ready": vector_store.index_exists(),
        "indexed_documents": len(manifest.get("documents", {})),
        "total_vectors": manifest.get("total_vectors", 0),
        "chat_ui_url": config.CHAT_UI_URL,
        "supported_extensions": list(config.SUPPORTED_EXTENSIONS),
        "max_upload_mb": config.MAX_UPLOAD_MB,
    }
