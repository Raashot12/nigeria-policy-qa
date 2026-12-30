"""Tests for the shared data types in policy_qa.core.models."""

import dataclasses

import pytest

from policy_qa.core.models import Chunk, Document


def test_chunk_is_immutable() -> None:
    c = Chunk(chunk_id="d:s0", doc_id="d", text="Hi.", start_char=0, end_char=3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.text = "changed"  # type: ignore[misc]


def test_chunk_rejects_end_before_start() -> None:
    with pytest.raises(ValueError):
        Chunk(chunk_id="d:s0", doc_id="d", text="x", start_char=5, end_char=2)


def test_chunk_rejects_negative_start() -> None:
    with pytest.raises(ValueError):
        Chunk(chunk_id="d:s0", doc_id="d", text="x", start_char=-1, end_char=2)


def test_document_defaults() -> None:
    d = Document(doc_id="d", source="d.txt", text="t")
    assert d.pages == ()
    assert dict(d.metadata) == {}


def test_answer_and_citation_are_frozen() -> None:
    import dataclasses

    import pytest

    from policy_qa.core.models import Answer, Citation

    citation = Citation(number=1, doc_id="d", page=3, quote="Hospitals will receive new equipment.")
    answer = Answer(question="q", text="t [1].", citations=(citation,), hits=(), status="answered")
    with pytest.raises(dataclasses.FrozenInstanceError):
        answer.status = "not_found"  # type: ignore[misc]
    assert answer.citations[0].page == 3
