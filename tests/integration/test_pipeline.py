"""End-to-end tests of the pipeline: load -> clean -> split -> index -> search."""

from pathlib import Path

from policy_qa.ingest.text_loader import TextLoader
from policy_qa.pipeline import keyword_search, load_document, prepare_chunks, word_statistics
from policy_qa.text.cleaning import clean_text


def test_load_document_uses_the_text_loader(sample_speech_path: Path) -> None:
    doc = load_document(sample_speech_path)
    assert doc.doc_id == "budget_speech_sample"
    assert "Appropriation Bill" in doc.text


def test_prepare_chunks_splits_the_cleaned_text(sample_speech_path: Path) -> None:
    doc = TextLoader().load(sample_speech_path)
    chunks = prepare_chunks(doc)
    assert len(chunks) == 7
    assert chunks[0].chunk_id == "budget_speech_sample:s0"
    assert chunks[0].text == "BUDGET SPEECH 2026"


def test_hits_point_into_the_cleaned_text(sample_speech_path: Path) -> None:
    doc = TextLoader().load(sample_speech_path)
    cleaned = clean_text(doc.text)
    hits = keyword_search(doc, "education healthcare", k=5)
    assert hits
    assert all(cleaned[h.chunk.start_char : h.chunk.end_char] == h.chunk.text for h in hits)
    assert any("infrastructure" in h.chunk.text for h in hits)  # the hyphen repair worked


def test_keyword_search_for_two_topics(sample_speech_path: Path) -> None:
    hits = keyword_search(load_document(sample_speech_path), "inflation subsidy", k=10)
    assert [h.chunk.chunk_id for h in hits] == [
        "budget_speech_sample:s4",
        "budget_speech_sample:s5",
        "budget_speech_sample:s6",
    ]
    assert all(h.score == 0.5 for h in hits)


def test_word_statistics(sample_speech_path: Path) -> None:
    stats = word_statistics(load_document(sample_speech_path), top_n=3)
    assert stats.total_words == 56
    assert stats.unique_words <= stats.total_words
    assert len(stats.top_words) == 3
    assert ("education", 2) in word_statistics(load_document(sample_speech_path)).top_words
