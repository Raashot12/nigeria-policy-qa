"""Spec tests for clean_pages. Together, they define "correct" for Stage 3 part 1, Task 4.

A running header or footer is printed on (almost) every page of a PDF. Stage 1's clean_text only
spots a line repeated within the text it is given, so it never sees a header that appears once per
page. clean_pages looks across ALL the pages of a document first, then cleans each page.
"""

from pathlib import Path

from policy_qa.core.models import Document, Page
from policy_qa.ingest.pdf_loader import PdfLoader
from policy_qa.text.cleaning import clean_pages

HEADER = "Federal Budget Office"


def make_doc(*page_texts: str) -> Document:
    pages = tuple(Page(n, text) for n, text in enumerate(page_texts, start=1))
    return Document(
        doc_id="d",
        source="d.pdf",
        text="\n\n".join(page_texts),
        pages=pages,
        metadata={"year": "2026"},
    )


def test_removes_a_header_on_most_pages() -> None:
    doc = make_doc(
        f"{HEADER}\nSchools first.", "", f"{HEADER}\nHospitals next.", f"{HEADER}\nRoads."
    )
    cleaned = clean_pages(doc)
    assert [page.text for page in cleaned.pages] == [
        "Schools first.",
        "",
        "Hospitals next.",
        "Roads.",
    ]


def test_header_matches_whatever_its_spacing() -> None:
    doc = make_doc(f"  {HEADER}\nA.", f"{HEADER}   \nB.", f"\t{HEADER}\nC.")
    assert [page.text for page in clean_pages(doc).pages] == ["A.", "B.", "C."]


def test_keeps_a_line_on_too_few_pages() -> None:
    """On 2 of 4 pages: not a running header (it needs at least 3 pages)."""
    doc = make_doc(f"{HEADER}\nA.", f"{HEADER}\nB.", "C.", "D.")
    assert HEADER in clean_pages(doc).pages[0].text


def test_needs_at_least_half_the_pages() -> None:
    """On 3 of 8 pages: repeated, but not on half the pages, so it stays."""
    texts = [f"{HEADER}\nX{n}." if n < 3 else f"Y{n}." for n in range(8)]
    assert HEADER in clean_pages(make_doc(*texts)).pages[0].text


def test_short_documents_keep_everything() -> None:
    """With fewer than 3 pages, nothing is removed for repeating."""
    doc = make_doc(f"{HEADER}\nA.", f"{HEADER}\nB.")
    assert all(HEADER in page.text for page in clean_pages(doc).pages)


def test_page_number_lines_removed_by_clean_text() -> None:
    doc = make_doc("Schools first.\nPage 1", "Hospitals next.\nPage 2")
    assert [page.text for page in clean_pages(doc).pages] == ["Schools first.", "Hospitals next."]


def test_page_numbers_and_count_unchanged() -> None:
    doc = make_doc(f"{HEADER}\nA.", "", f"{HEADER}\nC.", f"{HEADER}\nD.")
    assert [page.number for page in clean_pages(doc).pages] == [1, 2, 3, 4]


def test_text_is_the_cleaned_pages_joined() -> None:
    cleaned = clean_pages(make_doc(f"{HEADER}\nA.", "", f"{HEADER}\nC.", f"{HEADER}\nD."))
    assert cleaned.text == "\n\n".join(page.text for page in cleaned.pages)


def test_keeps_doc_id_source_and_metadata() -> None:
    cleaned = clean_pages(make_doc("A.", "B."))
    assert (cleaned.doc_id, cleaned.source, dict(cleaned.metadata)) == (
        "d",
        "d.pdf",
        {"year": "2026"},
    )


def test_input_not_changed() -> None:
    doc = make_doc(f"{HEADER}\nA.", f"{HEADER}\nB.", f"{HEADER}\nC.")
    clean_pages(doc)
    assert doc.pages[0].text == f"{HEADER}\nA."


def test_real_fixture_pdf(sample_pdf_path: Path) -> None:
    """The header (pages 1, 3, 4 of 4) and every "Page N" footer are gone; page 2 stays empty."""
    cleaned = clean_pages(PdfLoader().load(sample_pdf_path))
    assert HEADER not in cleaned.text
    assert "Page 1" not in cleaned.text
    assert cleaned.pages[1].text == ""
    assert cleaned.pages[0].text.startswith("2026 Budget Summary")
