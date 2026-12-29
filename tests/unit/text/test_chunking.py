"""Spec tests for chunk_document. Together, they define "correct" for Stage 3 part 1, Task 5.

A chunk ("passage") is a run of whole sentences from ONE page, so every search result can cite
its exact page. Sentences come from Stage 1's split_sentences, run on each page's text.
"""

from pathlib import Path

import pytest

from policy_qa.core.models import Document, Page
from policy_qa.ingest.pdf_loader import PdfLoader
from policy_qa.text.chunking import chunk_document
from policy_qa.text.cleaning import clean_pages

# Five-word sentences, so word counts are easy to follow.
S0 = "Alpha schools get more money."
S1 = "Bravo hospitals get new beds."
S2 = "Charlie roads will be repaired."
S3 = "Delta farmers receive cheap loans."


def make_doc(*page_texts: str) -> Document:
    pages = tuple(Page(n, text) for n, text in enumerate(page_texts, start=1))
    return Document(doc_id="d", source="d.pdf", text="\n\n".join(page_texts), pages=pages)


def texts(doc: Document, **settings: int) -> list[str]:
    return [chunk.text for chunk in chunk_document(doc, **settings)]


def test_every_chunk_is_on_one_page_and_traceable() -> None:
    doc = make_doc(f"{S0} {S1} {S2}", "", f"{S3} {S0}")
    for chunk in chunk_document(doc, max_words=12):
        assert doc.text[chunk.start_char : chunk.end_char] == chunk.text
        assert chunk.text in doc.pages[chunk.page - 1].text  # never crosses a page


def test_groups_sentences_up_to_max_words() -> None:
    doc = make_doc(f"{S0} {S1} {S2} {S3}")
    assert texts(doc, max_words=10, overlap_sentences=0) == [f"{S0} {S1}", f"{S2} {S3}"]


def test_overlap_repeats_the_last_sentence() -> None:
    doc = make_doc(f"{S0} {S1} {S2} {S3}")
    assert texts(doc, max_words=10, overlap_sentences=1) == [
        f"{S0} {S1}",
        f"{S1} {S2}",
        f"{S2} {S3}",
    ]


def test_long_sentence_is_its_own_chunk() -> None:
    long = "This one sentence is much longer than the limit of ten words allows."
    doc = make_doc(f"{S0} {long} {S1}")
    assert texts(doc, max_words=10, overlap_sentences=1) == [S0, long, S1]


def test_overlap_never_stops_the_chunks_moving_forward() -> None:
    """Overlap 2 with chunks of 2 sentences: each chunk still starts one sentence later."""
    doc = make_doc(f"{S0} {S1} {S2}")
    assert texts(doc, max_words=10, overlap_sentences=2) == [f"{S0} {S1}", f"{S1} {S2}"]


def test_blank_page_gives_no_chunks_and_ids_keep_page_numbers() -> None:
    """Review Focus 3: page 2 is blank, so there are chunks on pages 1 and 3 only."""
    chunks = chunk_document(make_doc(S0, "", S1))
    assert [(c.chunk_id, c.page) for c in chunks] == [("d:p1:c0", 1), ("d:p3:c0", 3)]


def test_chunk_ids_count_within_each_page() -> None:
    doc = make_doc(f"{S0} {S1} {S2} {S3}", S0)
    ids = [c.chunk_id for c in chunk_document(doc, max_words=10, overlap_sentences=0)]
    assert ids == ["d:p1:c0", "d:p1:c1", "d:p2:c0"]


def test_chunks_belong_to_the_document() -> None:
    assert {c.doc_id for c in chunk_document(make_doc(S0, S1))} == {"d"}


def test_defaults_keep_a_short_page_whole() -> None:
    """Defaults: max_words=150, overlap_sentences=1."""
    assert texts(make_doc(f"{S0} {S1}")) == [f"{S0} {S1}"]


@pytest.mark.parametrize(
    "settings", [{"max_words": 0}, {"max_words": -5}, {"overlap_sentences": -1}]
)
def test_bad_settings_raise(settings: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        chunk_document(make_doc(S0), **settings)


def test_empty_document_gives_no_chunks() -> None:
    assert chunk_document(make_doc("", "  ")) == []


def test_cleaned_fixture_pdf(sample_pdf_path: Path) -> None:
    doc = clean_pages(PdfLoader().load(sample_pdf_path))
    chunks = chunk_document(doc, max_words=20, overlap_sentences=0)
    assert {c.page for c in chunks} == {1, 3, 4}
    for chunk in chunks:
        assert doc.text[chunk.start_char : chunk.end_char] == chunk.text
