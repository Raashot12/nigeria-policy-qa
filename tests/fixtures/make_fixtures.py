"""Rebuild the Stage 3 test fixtures: tiny PDFs, a saved web page, a corpus and a golden set.

Run it from the project root after changing anything here, and commit what it writes:

    uv run python tests/fixtures/make_fixtures.py

The outputs are committed, so tests never need this script (or fpdf2) to run.
"""

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from fpdf import FPDF
from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).parent
FIXED_DATE = datetime(2026, 1, 1, tzinfo=UTC)  # so the PDF bytes (and checksums) never change

HEADER = "Federal Budget Office"
PAGES: list[list[str]] = [
    [
        "2026 Budget Summary",
        "The 2026 budget allocates more money to schools and universities. "
        "Teachers will receive new training.",
    ],
    [],  # a completely blank page in the middle (design Review Focus 3)
    [
        "Primary health care centres will be renovated in every state. "
        "Hospitals will receive new equipment."
    ],
    [
        "Road construction continues on the coastal highway. "
        "Bridges will be repaired before the rainy season."
    ],
]

HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>2026 Budget Speech</title>
<style>p { color: black; }</style></head>
<body>
<nav>Home | About</nav>
<h1>2026 Budget Speech</h1>
<p>The budget sets aside \u20a63.5 trillion for \u201ccritical\u201d infrastructure \u2013
roads and rail.</p>
<p>Security spending rises to protect farmers.</p>
<div class="news-detail-sidebar"><h3>Latest News</h3><ul><li>Minister visits Kano</li></ul></div>
<script>var x = 1;</script>
<footer>Copyright State House</footer>
</body></html>
"""

GOLDEN = [
    {
        "id": "q1",
        "question": "money for schools",
        "doc_id": "sample_report",
        "pages": [1],
        "evidence": "allocates more money to schools",
        "split": "dev",
    },
    {
        "id": "q2",
        "question": "hospital equipment",
        "doc_id": "sample_report",
        "pages": [3],
        "evidence": "Hospitals will receive new equipment",
        "split": "dev",
    },
    {
        "id": "q3",
        "question": "repairing bridges",
        "doc_id": "sample_report",
        "pages": [4],
        "evidence": "Bridges will be repaired",
        "split": "test",
    },
    {
        "id": "q4",
        "question": "spending on security",
        "doc_id": "sample_speech",
        "pages": [1],
        "evidence": "Security spending rises",
        "split": "dev",
    },
]


def make_sample_report(path: Path) -> None:
    pdf = FPDF()
    pdf.set_creation_date(FIXED_DATE)
    pdf.set_auto_page_break(False)
    for number, paragraphs in enumerate(PAGES, start=1):
        pdf.add_page()
        if not paragraphs:
            continue  # nothing at all on this page, not even the header
        pdf.set_font("Helvetica", size=9)
        pdf.cell(0, 8, HEADER, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=12)
        for paragraph in paragraphs:
            pdf.multi_cell(0, 7, paragraph, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(4)
        pdf.set_y(-20)
        pdf.set_font("Helvetica", size=9)
        pdf.cell(0, 8, f"Page {number}")
    pdf.output(str(path))


def make_encrypted(source: Path, path: Path) -> None:
    writer = PdfWriter()
    writer.add_page(PdfReader(source).pages[0])
    writer.add_metadata({"/CreationDate": "D:20260101000000Z"})
    writer.encrypt("secret")
    with path.open("wb") as f:
        writer.write(f)


def make_image_only(path: Path) -> None:
    """Two pages with no text at all: what a scanned document looks like to a text extractor."""
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.add_blank_page(width=595, height=842)
    with path.open("wb") as f:
        writer.write(f)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_corpus(report: Path, speech: Path, corpus: Path) -> None:
    corpus.mkdir(exist_ok=True)
    shutil.copy(report, corpus / "sample_report.pdf")
    shutil.copy(speech, corpus / "sample_speech.html")
    rows = [
        (
            "sample_report",
            "Sample budget report",
            "2026",
            "Test Office",
            "pdf",
            "https://example.org/sample_report.pdf",
            sha256(report),
            "4",
            "2026-01-01",
        ),
        (
            "sample_speech",
            "Sample budget speech",
            "2026",
            "Test House",
            "html",
            "https://example.org/sample_speech.html",
            sha256(speech),
            "1",
            "2026-01-01",
        ),
    ]
    header = "doc_id,title,year,publisher,format,url,sha256,pages,fetched"
    lines = [header, *(",".join(row) for row in rows)]
    (corpus / "sources.csv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    report = HERE / "sample_report.pdf"
    speech = HERE / "sample_speech.html"
    make_sample_report(report)
    make_encrypted(report, HERE / "encrypted.pdf")
    make_image_only(HERE / "image_only.pdf")
    speech.write_text(HTML, encoding="utf-8", newline="\n")
    make_corpus(report, speech, HERE / "corpus")
    golden = "\n".join(json.dumps(entry) for entry in GOLDEN) + "\n"
    (HERE / "golden_sample.jsonl").write_text(golden, encoding="utf-8", newline="\n")
    print("Fixtures written to", HERE)


if __name__ == "__main__":
    main()
