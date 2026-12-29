"""Spec tests for PdfLoader. Together, they define "correct" for Stage 3 part 1, Task 3.

The fixture PDFs are made by tests/fixtures/make_fixtures.py: sample_report.pdf has 4 pages
(page 2 completely blank), encrypted.pdf is locked with a password, and image_only.pdf has no
text at all, which is what a scanned document looks like to a text extractor.
"""

from pathlib import Path

import pytest

from policy_qa.core.exceptions import DocumentLoadError
from policy_qa.core.interfaces import Loader
from policy_qa.ingest.pdf_loader import PdfLoader


def test_loads_every_page(sample_pdf_path: Path) -> None:
    doc = PdfLoader().load(sample_pdf_path)
    assert doc.doc_id == "sample_report"
    assert doc.source == str(sample_pdf_path)
    assert [page.number for page in doc.pages] == [1, 2, 3, 4]
    assert "schools and universities" in doc.pages[0].text
    assert "Hospitals" in doc.pages[2].text
    assert "Bridges" in doc.pages[3].text


def test_blank_page_is_kept_so_later_pages_keep_their_numbers(sample_pdf_path: Path) -> None:
    """Review Focus 3: page 2 is blank, and page 3 must still be page 3."""
    doc = PdfLoader().load(sample_pdf_path)
    assert doc.pages[1].number == 2
    assert doc.pages[1].text.strip() == ""
    assert doc.pages[2].number == 3


def test_text_is_the_pages_joined_by_a_blank_line(sample_pdf_path: Path) -> None:
    doc = PdfLoader().load(sample_pdf_path)
    assert doc.text == "\n\n".join(page.text for page in doc.pages)


def test_page_text_is_raw(sample_pdf_path: Path) -> None:
    """The loader doesn't clean: the running header is still there (clean_pages removes it)."""
    assert "Federal Budget Office" in PdfLoader().load(sample_pdf_path).pages[0].text


def test_is_a_loader() -> None:
    assert isinstance(PdfLoader(), Loader)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DocumentLoadError, match="not found"):
        PdfLoader().load(tmp_path / "nope.pdf")


def test_not_a_pdf(tmp_path: Path) -> None:
    p = tmp_path / "fake.pdf"
    p.write_text("hello", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="could not read"):
        PdfLoader().load(p)


def test_encrypted(encrypted_pdf_path: Path) -> None:
    with pytest.raises(DocumentLoadError, match="encrypted"):
        PdfLoader().load(encrypted_pdf_path)


def test_scanned(image_only_pdf_path: Path) -> None:
    with pytest.raises(DocumentLoadError, match=r"no extractable text \(scanned\?\)"):
        PdfLoader().load(image_only_pdf_path)
