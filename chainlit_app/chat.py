"""Chainlit frontend for the local document RAG chatbot.

All ingestion and RAG logic lives in the FastAPI backend; this file only
uploads files to POST /documents/upload, lists them via GET /documents and
sends questions to POST /chat.

Run (from q2_rag_chatbot/, with the API already running):
    chainlit run chainlit_app/chat.py --port 8001
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import chainlit as cl
import httpx

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
# Keep in sync with the backend's RAG_MAX_HISTORY_TURNS (user/assistant pairs).
MAX_HISTORY_TURNS = int(os.getenv("RAG_MAX_HISTORY_TURNS", "1"))
MAX_UPLOAD_MB = int(os.getenv("RAG_MAX_UPLOAD_MB", "25"))
MAX_FILES_PER_UPLOAD = 10
# Ingestion embeds every chunk locally and answers run on CPU, so be patient.
UPLOAD_TIMEOUT = httpx.Timeout(float(os.getenv("RAG_UPLOAD_TIMEOUT", "600")), connect=5.0)
CHAT_TIMEOUT = httpx.Timeout(float(os.getenv("RAG_CHAT_TIMEOUT", "360")), connect=5.0)

# Extension -> MIME type sent to the backend (keep in sync with SUPPORTED_EXTENSIONS)
MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
}
ACCEPT = {mime: [ext] for ext, mime in MIME_TYPES.items()}
SUPPORTED_LABEL = ", ".join(ext.lstrip(".").upper() for ext in MIME_TYPES)

ADD_ACTION = "add_documents"
LIBRARY_ACTION = "show_library"
CHAT_ACTION = "start_chatting"
API_DOWN_MESSAGE = (
    f"❌ Cannot reach the backend API at `{API_URL}`.\n\n"
    "Start it in another terminal with `python run_api.py`, then try again."
)


# --- Backend calls -----------------------------------------------------------

def _error_detail(resp: httpx.Response) -> str:
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text or f"HTTP {resp.status_code}"
    if isinstance(detail, list):  # FastAPI validation errors
        return "; ".join(str(d.get("msg", d)) for d in detail)
    return str(detail)


async def api_health() -> dict[str, Any] | None:
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{API_URL}/health")
            resp.raise_for_status()
            return resp.json()
    except (httpx.HTTPError, ValueError):
        return None


async def api_documents() -> list[dict[str, Any]] | None:
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{API_URL}/documents")
            resp.raise_for_status()
            return resp.json()
    except (httpx.HTTPError, ValueError):
        return None


async def api_upload(path: str, filename: str) -> tuple[bool, str]:
    """Upload one file; returns (ok, markdown status line)."""
    name = Path(filename).name
    mime = MIME_TYPES.get(Path(name).suffix.lower())
    if mime is None:
        return False, f"❌ **{name}**: unsupported type. Use {SUPPORTED_LABEL}."
    try:
        with open(path, "rb") as fh:
            async with httpx.AsyncClient(timeout=UPLOAD_TIMEOUT) as client:
                resp = await client.post(f"{API_URL}/documents/upload",
                                         files={"file": (name, fh, mime)})
    except httpx.ConnectError:
        return False, API_DOWN_MESSAGE
    except httpx.TimeoutException:
        return False, f"❌ **{name}**: indexing timed out. The file may be very large."
    except OSError as exc:
        return False, f"❌ **{name}**: could not read the uploaded file ({exc})."
    except httpx.HTTPError as exc:
        return False, f"❌ **{name}**: upload failed ({exc})."

    if resp.status_code != 200:
        return False, f"❌ **{name}**: {_error_detail(resp)}"

    data = resp.json()
    pages = (f"{data['pages_with_text']}/{data['total_pages']} pages, "
             if data["file_type"] == "pdf" else "")
    skipped = (f" (skipped pages without text: {data['skipped_pages']})"
               if data["skipped_pages"] else "")
    return True, f"✅ **{data['document_name']}**: {pages}{data['indexed_chunks']} passages indexed{skipped}"


async def api_chat(question: str, history: list[dict[str, str]]) -> tuple[dict | None, str | None]:
    """Ask the backend; returns (response_json, error_markdown)."""
    try:
        async with httpx.AsyncClient(timeout=CHAT_TIMEOUT) as client:
            resp = await client.post(f"{API_URL}/chat",
                                     json={"question": question, "history": history})
    except httpx.ConnectError:
        return None, API_DOWN_MESSAGE
    except httpx.TimeoutException:
        return None, "❌ The model took too long to answer. Check that Ollama is running and try again."
    except httpx.HTTPError as exc:
        return None, f"❌ Request failed: {exc}"

    if resp.status_code == 200:
        return resp.json(), None
    if resp.status_code == 409:
        return None, "📄 No documents have been indexed yet. Please add a document first."
    if resp.status_code == 503:
        return None, f"❌ Local model unavailable: {_error_detail(resp)}"
    return None, f"❌ Error ({resp.status_code}): {_error_detail(resp)}"


# --- UI helpers ------------------------------------------------------------------

def _actions(*names: str) -> list[cl.Action]:
    catalog = {
        ADD_ACTION: cl.Action(name=ADD_ACTION, payload={}, label="Add documents", icon="upload"),
        LIBRARY_ACTION: cl.Action(name=LIBRARY_ACTION, payload={}, label="My documents", icon="library"),
        CHAT_ACTION: cl.Action(name=CHAT_ACTION, payload={}, label="Start chatting", icon="message-circle"),
    }
    return [catalog[n] for n in names]


def _library_markdown(docs: list[dict[str, Any]]) -> str:
    if not docs:
        return "No documents are indexed yet."
    rows = "\n".join(
        f"| {d['source_name']} | {d['file_type'].upper()} | "
        f"{d['total_pages'] if d['file_type'] == 'pdf' else '-'} | {d['chunks']} |"
        for d in docs
    )
    return (
        f"**Indexed documents ({len(docs)})**\n\n"
        "| Document | Type | Pages | Passages |\n|---|---|---:|---:|\n"
        f"{rows}\n\nManage them on the [Folio library page]({API_URL}/)."
    )


async def ingest_files(files: list[tuple[str, str]]) -> None:
    """Index files one after another, updating a status line for each."""
    ok_count = 0
    for i, (path, name) in enumerate(files, start=1):
        counter = f" ({i}/{len(files)})" if len(files) > 1 else ""
        status = cl.Message(
            content=f"⏳ Indexing **{Path(name).name}**{counter}: reading → chunking → "
                    "embedding locally → saving to FAISS…"
        )
        await status.send()
        ok, text = await api_upload(path, name)
        ok_count += ok
        status.content = text
        await status.update()

    if ok_count:
        await cl.Message(
            content=(f"{ok_count} of {len(files)} file(s) indexed. "
                     "Add more documents, or ask your question below."),
            actions=_actions(ADD_ACTION, LIBRARY_ACTION, CHAT_ACTION),
        ).send()
    else:
        await cl.Message(content="Nothing was indexed. Please try another file.",
                         actions=_actions(ADD_ACTION)).send()


async def ask_for_files(prompt: str) -> None:
    files = await cl.AskFileMessage(
        content=prompt,
        accept=ACCEPT,
        max_size_mb=MAX_UPLOAD_MB,
        max_files=MAX_FILES_PER_UPLOAD,
        timeout=600,
    ).send()
    if files:
        await ingest_files([(f.path, f.name) for f in files])


def _format_citations(citations: list[dict[str, Any]]) -> str:
    seen: list[str] = []
    for c in citations:
        label = (f"{c['source_name']}, page {c['page']}"
                 if c.get("file_type", "pdf") == "pdf" else c["source_name"])
        if label not in seen:
            seen.append(label)
    return "\n\n**Sources:** " + "; ".join(seen) if seen else ""


def _remember(history: list[dict[str, str]], user_text: str, answer: str) -> list[dict[str, str]]:
    history = history + [{"role": "user", "content": user_text},
                         {"role": "assistant", "content": answer}]
    return history[-MAX_HISTORY_TURNS * 2:] if MAX_HISTORY_TURNS > 0 else []


# --- Chainlit handlers -------------------------------------------------------------

@cl.on_chat_start
async def on_chat_start() -> None:
    # user_session is per browser tab/session, so histories never mix.
    cl.user_session.set("history", [])

    health = await api_health()
    if health is None:
        await cl.Message(content=API_DOWN_MESSAGE).send()
        return
    if not health["ollama"].get("reachable"):
        await cl.Message(content=f"⚠️ Ollama problem: {health['ollama'].get('error')}").send()

    docs = await api_documents() or []
    if docs:
        await cl.Message(
            content=(f"{_library_markdown(docs)}\n\n"
                     "Ask a question about them, or add more documents first."),
            actions=_actions(ADD_ACTION, CHAT_ACTION),
        ).send()
    else:
        await ask_for_files(
            f"**Welcome to Folio.** Add one or more documents ({SUPPORTED_LABEL}), then press "
            "**Submit**. Each file is read, chunked, embedded locally and stored in FAISS."
        )


@cl.action_callback(ADD_ACTION)
async def on_add_action(action: cl.Action) -> None:
    await ask_for_files(f"Choose one or more files ({SUPPORTED_LABEL}), then press **Submit**.")


@cl.action_callback(LIBRARY_ACTION)
async def on_library_action(action: cl.Action) -> None:
    docs = await api_documents()
    content = API_DOWN_MESSAGE if docs is None else _library_markdown(docs)
    await cl.Message(content=content, actions=_actions(ADD_ACTION, CHAT_ACTION)).send()


@cl.action_callback(CHAT_ACTION)
async def on_chat_action(action: cl.Action) -> None:
    await cl.Message(
        content="Go ahead: type your question below. Answers come only from your documents, "
                "and you can ask follow-ups like *\"Can it be carried forward?\"*"
    ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    # Files attached with the paperclip are indexed before answering.
    attached: list[tuple[str, str]] = []
    for element in message.elements or []:
        name = element.name or "document"
        if Path(name).suffix.lower() not in MIME_TYPES or not getattr(element, "path", None):
            await cl.Message(content=f"⚠️ Skipped **{name}**: supported types are {SUPPORTED_LABEL}.").send()
            continue
        attached.append((element.path, name))
    if attached:
        await ingest_files(attached)

    question = (message.content or "").strip()
    if not question:
        return

    history: list[dict[str, str]] = cl.user_session.get("history") or []
    reply = cl.Message(content="🔎 Searching your documents…")
    await reply.send()

    data, error = await api_chat(question, history)
    if error:
        reply.content = error
        reply.actions = _actions(ADD_ACTION) if "add a document" in error.lower() else []
        await reply.update()
        return

    reply.content = data["answer"] + (
        _format_citations(data["citations"]) if data["status"] == "answered" else ""
    )
    await reply.update()

    # Only grounded answers become context for follow-ups. Store the resolved
    # (standalone) question so the topic survives even a 1-turn history window.
    if data["status"] == "answered":
        cl.user_session.set("history", _remember(history, data["standalone_question"], data["answer"]))
