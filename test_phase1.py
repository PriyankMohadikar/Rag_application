"""Phase 1 smoke test: ingest -> save -> reload -> retrieve.

Usage (from q2_rag_chatbot/, with Ollama running):
    python test_phase1.py                         # uses a generated sample PDF
    python test_phase1.py path/to/your.pdf --query "your question"

The index is written to data/faiss_index/ (rebuilt from scratch each run).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from app.core import config
from app.services import vector_store
from app.services.ingest_service import (
    EmptyPDFError,
    PDFValidationError,
    ScannedPDFError,
    ingest_pdf,
    validate_pdf,
)

SAMPLE_PAGES = [
    [
        "Acme Corp Employee Handbook - Introduction",
        "",
        "This handbook describes the workplace guidelines that apply to all",
        "full-time employees of Acme Corp. It covers working hours, remote",
        "work, equipment and conduct. Employees should read it during their",
        "first week and contact Human Resources with any questions.",
    ],
    [
        "Section 2 - Annual Leave",
        "",
        "Full-time employees accrue 24 days of paid annual leave per year.",
        "Leave requests must be submitted in the HR portal at least two weeks",
        "in advance and approved by the line manager. Up to five unused days",
        "may be carried over into the next calendar year.",
    ],
    [
        "Section 3 - IT Equipment",
        "",
        "Each employee receives a company laptop. Lost or stolen devices must",
        "be reported to the IT service desk within 24 hours. Personal software",
        "must not be installed without approval from the security team.",
    ],
]


def write_text_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Write a minimal valid PDF with one Helvetica text block per page (no extra deps)."""
    n = len(pages)
    page_ids = [4 + 2 * i for i in range(n)]
    kids = " ".join(f"{p} 0 R" for p in page_ids)
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, lines in enumerate(pages):
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_ids[i] + 1} 0 R >>".encode()
        )
        ops = ["BT", "/F1 11 Tf", "14 TL", "50 740 Td"]
        for line in lines:
            esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"({esc}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for num, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return path


def check_edge_cases(tmp: Path) -> None:
    print("\n[1] Edge-case validation")
    cases = {
        "missing file": (tmp / "nope.pdf", PDFValidationError),
        "wrong extension": (tmp / "notes.txt", PDFValidationError),
        "zero-byte PDF": (tmp / "empty.pdf", EmptyPDFError),
        "fake PDF header": (tmp / "fake.pdf", PDFValidationError),
        "scanned/no-text PDF": (tmp / "blank.pdf", ScannedPDFError),
    }
    (tmp / "notes.txt").write_text("hello")
    (tmp / "empty.pdf").write_bytes(b"")
    (tmp / "fake.pdf").write_text("this is not a pdf")
    write_text_pdf(tmp / "blank.pdf", [[], []])

    blank_index = tmp / "index_should_not_exist"
    for name, (path, expected) in cases.items():
        try:
            if name == "scanned/no-text PDF":
                ingest_pdf(path, index_dir=blank_index, append=False)
            else:
                validate_pdf(path)
        except expected as exc:
            print(f"  OK  {name}: {type(exc).__name__}: {exc}")
        else:
            raise AssertionError(f"{name}: expected {expected.__name__}")
    assert not blank_index.exists(), "a failed ingest must not write an index"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", nargs="?", help="PDF to ingest (default: generated sample)")
    parser.add_argument("--query", default="How many days of annual leave do employees get?")
    args = parser.parse_args()

    print("[0] Checking Ollama embedding model...")
    try:
        dim = vector_store.check_embedding_model()
    except vector_store.EmbeddingModelError as exc:
        print(f"  FAIL {exc}")
        return 1
    print(f"  OK  '{config.EMBEDDING_MODEL}' available at {config.OLLAMA_BASE_URL} (dim={dim})")

    with tempfile.TemporaryDirectory() as tmp:
        check_edge_cases(Path(tmp))

    if args.pdf:
        pdf_path = Path(args.pdf)
    else:
        config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        pdf_path = write_text_pdf(config.UPLOAD_DIR / "sample_handbook.pdf", SAMPLE_PAGES)

    print(f"\n[2] Ingesting {pdf_path} (chunk_size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
    result = ingest_pdf(pdf_path, append=False)
    print(f"  OK  {result.chunks} chunks from {result.pages_with_text}/{result.total_pages} pages; "
          f"{result.total_vectors} vectors saved to {result.index_dir}")
    assert vector_store.index_exists(), "index files were not written"

    print("\n[3] Reloading index from disk")
    store = vector_store.load_index()
    assert store.index.ntotal == result.total_vectors
    print(f"  OK  loaded {store.index.ntotal} vectors; manifest documents: "
          f"{list(vector_store.read_manifest()['documents'])}")

    print(f"\n[4] Retrieving top {config.RETRIEVAL_K} for: {args.query!r}")
    hits = vector_store.retrieve(args.query, store=store)
    assert hits, "no results returned"
    assert len(hits) <= config.RETRIEVAL_K
    for hit in hits:
        assert hit["source"] and hit["source_name"], "missing source metadata"
        assert isinstance(hit["page"], int) and hit["page"] >= 1, "missing page metadata"
        preview = hit["content"].replace("\n", " ")[:90]
        print(f"  #{hit['rank']} dist={hit['score']:.4f} {hit['source_name']} p.{hit['page']}: {preview}...")

    if not args.pdf:
        assert hits[0]["page"] == 2, f"expected the annual-leave page first, got page {hits[0]['page']}"
        print("  OK  top hit is the annual-leave page (p.2)")

    print("\nAll Phase 1 checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
