# Folio: Local Document RAG Chatbot

Add PDF, Word (DOCX), TXT or Markdown files, then ask questions about them. Answers come only from your documents, with source and page citations. Everything runs on your machine: Ollama for the models, FAISS for vector search, FastAPI for the backend, plus a landing page and a Chainlit chat UI.

![Python](https://img.shields.io/badge/python-3.10%2B-1E4D4A) ![FastAPI](https://img.shields.io/badge/FastAPI-backend-1E4D4A) ![Chainlit](https://img.shields.io/badge/Chainlit-chat%20UI-1E4D4A) ![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-B5562B) ![FAISS](https://img.shields.io/badge/FAISS-vector%20store-B5562B)

## Features

- **Fully local:** embeddings (`nomic-embed-text`) and answers (`qwen3:4b-instruct`) both run through Ollama, and no document text leaves the machine.
- **Multiple formats:** PDF (page-aware), DOCX, TXT and Markdown. Add files one at a time or several at once.
- **Grounded answers with citations:** the model may answer only from the retrieved passages. Each answer lists its source file and page, and when the documents don't contain the answer it says so instead of guessing.
- **Follow-up questions:** "Can it be carried forward?" is rewritten into a standalone query using the previous turn *before* the vector search.
- **Persistent index:** FAISS index and metadata are saved to disk and survive restarts.
- **Two front ends:** a landing page (upload queue and document library) and a Chainlit chat.
- **Clear errors:** scanned PDFs, empty or corrupt files, a missing index, Ollama down, missing models.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and the reasons behind it.

```
Landing page (:8000/) ─┐
                       ├─HTTP─▶ FastAPI (:8000) ──▶ loader (PDF/DOCX/TXT/MD) → text splitter
Chainlit UI (:8001) ───┘              │                          │
                                      │                   Ollama nomic-embed-text
                                      │                          ▼
                                      └── /chat ──▶ query rewrite → FAISS top-5 → Ollama qwen3 4B instruct → answer + citations
```

## Project structure

| Path | Purpose |
|---|---|
| `app/core/config.py` | All settings (models, paths, chunk size/overlap, top-k, history limit), overridable with env vars |
| `app/core/llm.py` | Ollama helpers: model checks and chat generation |
| `app/services/ingest_service.py` | File validation, text extraction (PDF page-by-page; DOCX/TXT/MD as one page), chunking |
| `app/services/vector_store.py` | Embeddings, FAISS build/save/load, top-k retrieval |
| `app/services/chat_service.py` | Follow-up rewriting, retrieval, grounded answering |
| `app/schemas/chat.py` | Pydantic request/response models |
| `app/routers/documents.py` | `POST /documents/upload`, `GET /documents` |
| `app/routers/chat.py` | `POST /chat` |
| `app/main.py` | FastAPI app, landing page at `/`, `GET /health` |
| `app/web/` | Landing page (`index.html`, `styles.css`, `app.js`): upload queue and document library |
| `chainlit_app/chat.py` | Chainlit frontend (calls the API only) |
| `run_api.py` | Starts the API with Uvicorn |
| `data/uploads/` | Uploaded documents (git-ignored) |
| `data/faiss_index/` | Persistent FAISS index: `index.faiss`, `index.pkl`, `manifest.json` (git-ignored) |
| `samples/` | Small fictional leave-policy PDF for trying the app |
| `test_phase1.py`, `test_phase2.py`, `test_phase3.py` | Test scripts for each phase |
| `docs/ARCHITECTURE.md` | Design notes |

## 1. Install

Requires Python 3.10+ (developed on 3.12) and [Ollama](https://ollama.com/download).

```bash
git clone https://github.com/PriyankMohadikar/Rag_application.git
cd Rag_application
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## 2. Ollama setup and models

Start Ollama (open the Ollama app, or run `ollama serve`), then download the models:

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

Check that both appear in the list:

```bash
ollama list
```

The default answer model is `qwen3:4b-instruct-2507-q4_K_M`, the non-thinking Qwen3 4B, which answers directly. Avoid the plain `qwen3:4b` tag: it is a "thinking" model that reasons for minutes on a CPU before answering, and it can't be switched off. To use another model, e.g. `set RAG_LLM_MODEL=llama3.2`.

## 3. Start the backend API (terminal 1)

```bash
python run_api.py
```

- **Landing page: http://127.0.0.1:8000/**. Add documents (drag and drop several; they're indexed one after another) and see the library of indexed documents.
- Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## 4. Start the Chainlit UI (terminal 2)

```bash
chainlit run chainlit_app/chat.py --port 8001
```

Open http://localhost:8001. Steps:

1. If nothing is indexed yet, choose one or more files (PDF, DOCX, TXT, MD) and press **Submit**. Each file gets its own status line, which changes to ✅ once it has been read, chunked, embedded and saved to FAISS.
2. Then either **Add documents** (step by step, one at a time) or **Start chatting**. **My documents** lists everything indexed.
3. Ask a question, e.g. *How many days of earned leave does an employee get?*
4. Ask follow-ups, e.g. *Can it be carried forward?* or *What is the maximum carry-forward limit?*
5. Add files at any time with the **Add documents** button or the 📎 attachment icon.

The index lives on disk in `data/faiss_index/`, so it survives restarting the API. A new chat starts with an empty conversation history.

## How answering works

1. **Follow-up rewriting.** If there is history, the latest question is rewritten into a standalone query (e.g. "Can it be carried forward?" → "Can earned leave be carried forward?") *before* searching FAISS. A vague question with nothing to refer to gets a clarification request.
2. **Retrieval.** The rewritten query is embedded with `nomic-embed-text`, and the top 5 chunks are retrieved, each with its source file and page.
3. **Grounded answer.** `qwen3:4b-instruct-2507-q4_K_M` (temperature 0.1, max 400 tokens) gets the retrieved chunks, the question and the last turn of history. The system prompt requires context-only answers, treats PDF text as untrusted data, and forbids inventing amounts or entitlements. If the context lacks the answer, the reply is *"The uploaded document does not provide sufficient information…"*.
4. **History.** Chainlit keeps history per session (`cl.user_session`). It stores only answered turns, bounded by `RAG_MAX_HISTORY_TURNS` (default 1). It stores the resolved standalone question, so the topic carries across a chain of follow-ups.

## Configuration

Set any of these as environment variables before starting the API or UI (in PyCharm: *Run Configuration → Environment variables*).

| Variable | Default | Used by |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | API |
| `RAG_EMBEDDING_MODEL` | `nomic-embed-text` | API |
| `RAG_LLM_MODEL` | `qwen3:4b-instruct-2507-q4_K_M` | API |
| `RAG_LLM_REASONING` | unset (only for thinking models) | API |
| `RAG_CHAT_UI_URL` | `http://localhost:8001` | Landing page |
| `RAG_LLM_TEMPERATURE` | `0.1` | API |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `800` / `150` | API |
| `RAG_RETRIEVAL_K` | `5` | API |
| `RAG_MAX_HISTORY_TURNS` | `1` | API + UI |
| `RAG_FAISS_INDEX_DIR` | `data/faiss_index` | API |
| `RAG_UPLOAD_DIR` | `data/uploads` | API |
| `RAG_MAX_UPLOAD_MB` | `25` | API + UI |
| `RAG_API_PORT` | `8000` | API |
| `RAG_API_URL` | `http://127.0.0.1:8000` | UI |

If you change the embedding model or chunk settings, rebuild the index from your PDF:

```bash
python -m app.services.ingest_service "path\to\file.pdf" --rebuild
```

## API reference

- `POST /documents/upload`: multipart field `file` (PDF, DOCX, TXT or MD). Returns the document name, page counts and indexed chunk count.
- `GET /documents`: lists indexed documents.
- `POST /chat`: `{"question": "...", "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`. Returns `answer`, `status` (`answered` | `insufficient_context` | `clarification_needed`), `standalone_question` and `citations` (source, page, snippet).

| Status | Meaning |
|---|---|
| 400 | Invalid, unsupported, empty or corrupt file |
| 409 | No document indexed yet |
| 413 | File too large |
| 422 | File has no extractable text (e.g. scanned PDF), or malformed request |
| 503 | Ollama not running or model missing |

## Tests

Run from the project root with Ollama running:

```bash
python test_phase1.py
python test_phase2.py
python test_phase3.py
```

- **Phase 1:** ingestion, saving, reloading and retrieval.
- **Phase 2:** the API in-process, using a temporary index.
- **Phase 3:** starts a real API process, then covers the missing-PDF case, upload, a 3-turn follow-up conversation, unrelated and unanswerable questions, and persistence after an API restart.

Phase 2 and 3 use temporary data folders and don't touch `data/`.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Cannot reach the backend API" in Chainlit | Start `python run_api.py` first; check `RAG_API_URL` |
| "Cannot reach Ollama" | Open the Ollama app or run `ollama serve` |
| "Model '…' is not installed" | `ollama pull nomic-embed-text` / `ollama pull qwen3:4b-instruct-2507-q4_K_M` |
| "No extractable text … scanned" | The PDF is image-only; OCR it first (e.g. with OCRmyPDF) |
| "No documents have been indexed yet" | Add a document on the landing page, in Chainlit or via `/docs` |
| "Index was built with '…'" | The embedding model changed; re-ingest with `--rebuild` |
| Slow first answer | Ollama loads the model on first use; later answers are faster |
| Port already in use | `python run_api.py --port 8002` and `set RAG_API_URL=http://127.0.0.1:8002`; Chainlit: `--port 8003` |
| Old test PDFs appear in citations | Delete the files in `data/faiss_index/` (keep `.gitkeep`) and upload again |

## Running in PyCharm

1. **Interpreter:** *Settings → Project → Python Interpreter → Add → Existing* → `.venv\Scripts\python.exe` inside the project folder.
2. **API run configuration:** *Run → Edit Configurations → + → Python*. Script: `run_api.py`. Working directory: the project root.
3. **Chainlit run configuration:** *+ → Python*. Switch "Script path" to **Module name**: `chainlit`. Parameters: `run chainlit_app/chat.py --port 8001`. Working directory: the project root.
4. Run the API first, then Chainlit, then open http://127.0.0.1:8000/ (landing page) or http://localhost:8001 (chat).

## License

Built as an academic project. Feel free to use it for learning.
