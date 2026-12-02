"""Phase 3 end-to-end test: real API process + the Chainlit app's HTTP helpers.

Usage (from q2_rag_chatbot/, with Ollama running):
    python test_phase3.py

Starts `run_api.py` on a spare port with a temporary data directory, then:
missing-PDF request -> upload -> 3-turn follow-up conversation -> unrelated and
unanswerable questions -> restart the API and check the FAISS index persisted.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
PORT = 8010
_TMP = Path(tempfile.mkdtemp(prefix="rag_phase3_"))
ENV = {
    **os.environ,
    "RAG_FAISS_INDEX_DIR": str(_TMP / "faiss_index"),
    "RAG_UPLOAD_DIR": str(_TMP / "uploads"),
    "PYTHONWARNINGS": "ignore",
}
os.environ["RAG_API_URL"] = f"http://127.0.0.1:{PORT}"

from chainlit_app import chat as ui  # noqa: E402  (reads RAG_API_URL at import)
from test_phase2 import SAMPLE_POLICY  # noqa: E402
from test_phase1 import write_text_pdf  # noqa: E402

failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(f"  {'PASS' if cond else 'FAIL'} {msg}")
    if not cond:
        failures.append(msg)


def start_api() -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "run_api.py", "--port", str(PORT)], cwd=ROOT, env=ENV,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(240):  # langchain/faiss imports can take a while on first start
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    proc.kill()
    raise RuntimeError("API did not start")


async def ask(question: str, history: list) -> tuple[dict | None, str | None, list]:
    data, err = await ui.api_chat(question, history)
    shown = data["answer"] if data else err
    print(f"\n  Q: {question}\n  A: {shown}")
    if data:
        print(f"     standalone={data['standalone_question']!r} status={data['status']} "
              f"cites={[(c['source_name'], c['page']) for c in data['citations']]}")
        if data["status"] == "answered":
            history = ui._remember(history, data["standalone_question"], data["answer"])
    return data, err, history


async def main() -> int:
    pdf = write_text_pdf(_TMP / "sample_leave_policy.pdf", SAMPLE_POLICY)

    print("[1] API down")
    _, err = await ui.api_chat("hello", [])
    check(err is not None and "Cannot reach" in err, "readable error when API is not running")

    api = start_api()
    try:
        print("\n[2] Missing PDF")
        _, err, _ = await ask("How many days of earned leave does an employee get?", [])
        check(err is not None and "No PDF" in err, "tells the user to upload a PDF first")

        print("\n[3] Upload")
        ok, msg = await ui.api_upload(str(_TMP / "notes.txt"), "notes.txt")
        check(not ok, f"missing/invalid file rejected: {msg[:70]}")
        ok, msg = await ui.api_upload(str(pdf), pdf.name)
        print("  " + msg.replace("\n", "\n  "))
        check(ok, "PDF uploaded and indexed")

        print("\n[4] Multi-turn conversation")
        h: list = []
        d1, _, h = await ask("How many days of earned leave does an employee get?", h)
        check(d1 and d1["status"] == "answered" and "21" in d1["answer"], "turn 1 answers 21 days")
        d2, _, h = await ask("Can it be carried forward?", h)
        check(d2 and "earned" in d2["standalone_question"].lower(), "turn 2 rewritten to earned leave")
        check(d2 and d2["status"] == "answered" and "45" in d2["answer"], "turn 2 uses earned-leave rule")
        d3, _, h = await ask("What is the maximum carry-forward limit?", h)
        check(d3 and d3["status"] == "answered" and "45" in d3["answer"], "turn 3 answers 45 days")
        check(len(h) <= ui.MAX_HISTORY_TURNS * 2, f"history bounded to {ui.MAX_HISTORY_TURNS} turn(s)")

        print("\n[5] Unrelated / unanswerable / fresh session")
        d, _, _ = await ask("What is the capital of France?", [])
        check(d and d["status"] == "insufficient_context", "unrelated question not answered from general knowledge")
        d, _, _ = await ask("How many days of maternity leave are allowed?", [])
        check(d and d["status"] == "insufficient_context", "unanswerable question reports insufficient info")
        d, _, _ = await ask("Can it be carried forward?", [])
        check(d and d["status"] == "clarification_needed", "new session with empty history asks to clarify")
    finally:
        api.terminate()
        api.wait(timeout=10)

    print("\n[6] Restart API -> index persisted")
    api = start_api()
    try:
        health = httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=5).json()
        check(health["index_ready"] and health["indexed_documents"] == 1, f"index reloaded: {health['total_vectors']} vectors")
        d, _, _ = await ask("What is the notice period for employees on probation?", [])
        check(d and d["status"] == "answered" and "15" in d["answer"], "answers from persisted index after restart")
    finally:
        api.terminate()
        api.wait(timeout=10)

    print(f"\n{'All Phase 3 checks passed.' if not failures else f'{len(failures)} check(s) failed: {failures}'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
