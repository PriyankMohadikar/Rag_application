"""Phase 2 API test: upload + chat (standalone, follow-up, unanswerable, no index).

Usage (from q2_rag_chatbot/, with Ollama running):
    python test_phase2.py

Runs the FastAPI app in-process against a temporary data directory, so your
real data/faiss_index/ is not touched. It also writes samples/sample_leave_policy.pdf
which you can upload manually through Swagger UI.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Point the app at a throwaway data dir BEFORE importing it (config reads env at import).
_TMP = Path(tempfile.mkdtemp(prefix="rag_phase2_"))
os.environ["RAG_FAISS_INDEX_DIR"] = str(_TMP / "faiss_index")
os.environ["RAG_UPLOAD_DIR"] = str(_TMP / "uploads")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from test_phase1 import write_text_pdf  # noqa: E402

SAMPLE_POLICY = [
    [
        "Acme Corp Leave Policy",
        "",
        "1. Earned Leave",
        "Every confirmed employee is entitled to 21 days of earned leave per calendar year.",
        "Earned leave is credited in two equal instalments, in January and July.",
        "Unused earned leave can be carried forward to the next year, subject to a",
        "maximum accumulation of 45 days. Earned leave beyond 45 days lapses.",
        "Accumulated earned leave can be encashed only at the time of separation.",
    ],
    [
        "2. Casual Leave",
        "Employees are entitled to 8 days of casual leave per calendar year.",
        "Casual leave cannot be carried forward. Any unused casual leave lapses on",
        "31 December. Casual leave cannot be combined with earned leave.",
        "",
        "3. Sick Leave",
        "Employees are entitled to 12 days of sick leave per calendar year.",
        "A medical certificate is required for sick leave longer than 2 consecutive days.",
        "Unused sick leave can be carried forward up to a maximum of 30 days.",
    ],
    [
        "4. Resignation and Notice Period",
        "Confirmed employees must serve a notice period of 60 days after resignation.",
        "Employees on probation must serve a notice period of 15 days.",
        "The notice period may be waived at the discretion of the department head.",
    ],
]


def show(title: str, resp) -> dict:
    body = resp.json()
    print(f"\n=== {title} -> HTTP {resp.status_code}")
    if "answer" in body:
        print(f"  status:     {body['status']}")
        print(f"  standalone: {body['standalone_question']}")
        print(f"  answer:     {body['answer']}")
        for c in body["citations"]:
            print(f"  cite:       {c['source_name']} p.{c['page']} ({c['chunk_id']})")
    else:
        print(f"  {body}")
    return body


def main() -> int:
    samples = Path(__file__).parent / "samples"
    samples.mkdir(exist_ok=True)
    pdf = write_text_pdf(samples / "sample_leave_policy.pdf", SAMPLE_POLICY)
    client = TestClient(app)
    failures = []

    def check(cond: bool, msg: str) -> None:
        print(f"  {'PASS' if cond else 'FAIL'} {msg}")
        if not cond:
            failures.append(msg)

    # 1. Before any PDF is indexed
    r = client.post("/chat", json={"question": "How many days of earned leave?", "history": []})
    show("Chat before any upload", r)
    check(r.status_code == 409, "returns 409 when nothing is indexed")

    # 2. Malformed requests
    r = client.post("/chat", json={"question": "   "})
    check(r.status_code == 422, "blank question rejected (422)")
    r = client.post("/chat", json={"question": "hi", "history": [{"role": "bot", "content": "x"}]})
    check(r.status_code == 422, "invalid history role rejected (422)")

    # 3. Invalid uploads
    r = client.post("/documents/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    check(r.status_code == 400, f"non-PDF rejected (400): {r.json()['detail']}")
    r = client.post("/documents/upload", files={"file": ("empty.pdf", b"", "application/pdf")})
    check(r.status_code == 400, f"empty file rejected (400): {r.json()['detail']}")
    r = client.post("/documents/upload", files={"file": ("bad.pdf", b"%PDF-1.4 garbage", "application/pdf")})
    check(r.status_code in (400, 422), f"corrupt PDF rejected ({r.status_code}): {r.json()['detail'][:90]}")
    blank = write_text_pdf(_TMP / "blank.pdf", [[]])
    r = client.post("/documents/upload", files={"file": ("scanned.pdf", blank.read_bytes(), "application/pdf")})
    check(r.status_code == 422, f"no-text PDF rejected (422): {r.json()['detail'][:90]}")

    # 4. Valid upload
    r = client.post("/documents/upload",
                    files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
    body = show("Upload sample policy", r)
    check(r.status_code == 200 and body["indexed_chunks"] > 0, "PDF indexed")

    # 5. Standalone question
    q1 = "How many days of earned leave does an employee get?"
    r = client.post("/chat", json={"question": q1, "history": []})
    a1 = show("Standalone question", r)
    check(a1["status"] == "answered" and "21" in a1["answer"], "answer mentions 21 days")
    check(any(c["page"] == 1 for c in a1["citations"]), "cites page 1")

    # 6. Follow-up that depends on the previous turn
    history = [{"role": "user", "content": q1}, {"role": "assistant", "content": a1["answer"]}]
    r = client.post("/chat", json={"question": "Can it be carried forward?", "history": history})
    a2 = show("Follow-up question", r)
    check("earned" in a2["standalone_question"].lower(), "follow-up rewritten to mention earned leave")
    check(a2["status"] == "answered" and "45" in a2["answer"], "answer uses the earned-leave rule (45 days)")
    check("cannot" not in a2["answer"].lower(), "did not confuse with the casual-leave rule")

    # 7. Question the PDF can't answer
    r = client.post("/chat", json={"question": "What is the company's maternity leave policy?", "history": []})
    a3 = show("Unanswerable question", r)
    check(a3["status"] == "insufficient_context", "reports insufficient information")

    # 8. Dangling follow-up with no history -> clarification
    r = client.post("/chat", json={"question": "Can it be carried forward?", "history": []})
    a4 = show("Ambiguous question without history", r)
    check(a4["status"] == "clarification_needed", "asks for clarification")

    print(f"\n{'All Phase 2 checks passed.' if not failures else f'{len(failures)} check(s) failed.'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
