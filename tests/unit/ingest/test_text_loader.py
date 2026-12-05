"""Spec tests for TextLoader. Together, these tests define what "correct" means for Task 3."""

from pathlib import Path

import pytest

from policy_qa.core.exceptions import DocumentLoadError
from policy_qa.core.interfaces import Loader
from policy_qa.core.models import Page
from policy_qa.ingest.text_loader import TextLoader


def test_loads_utf8_file(tmp_path: Path) -> None:
    p = tmp_path / "speech.txt"
    p.write_text("Education matters.", encoding="utf-8")
    doc = TextLoader().load(p)
    assert doc.doc_id == "speech"
    assert doc.source == str(p)
    assert doc.text == "Education matters."
    assert doc.pages == (Page(number=1, text="Education matters."),)


def test_strips_utf8_bom(tmp_path: Path) -> None:
    """Notepad can save an invisible BOM marker; it must not end up in the text."""
    p = tmp_path / "bom.txt"
    p.write_bytes(b"\xef\xbb\xbfHello")
    assert TextLoader().load(p).text == "Hello"


def test_falls_back_to_cp1252(tmp_path: Path) -> None:
    """Files saved from Word on Windows are often cp1252, not UTF-8."""
    p = tmp_path / "word.txt"
    p.write_bytes("“Education”".encode("cp1252"))
    assert TextLoader().load(p).text == "“Education”"


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(DocumentLoadError, match="not found"):
        TextLoader().load(tmp_path / "nope.txt")


def test_empty_file_raises(tmp_path: Path) -> None:
    p = tmp_path / "empty.txt"
    p.write_text("   \n", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="empty"):
        TextLoader().load(p)


def test_loads_the_sample_speech(sample_speech_path: Path) -> None:
    assert "Appropriation Bill" in TextLoader().load(sample_speech_path).text


def test_is_a_loader() -> None:
    assert isinstance(TextLoader(), Loader)
