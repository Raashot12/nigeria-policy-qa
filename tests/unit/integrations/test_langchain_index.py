"""Tests for the LangChain index: loading, splitting per page, saving, and refusing stale files.

Skipped when the optional extra isn't installed (`uv sync --extra langchain`).
"""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

pytest.importorskip("langchain_core")

from policy_qa.cli import app
from policy_qa.config import Settings, get_settings
from policy_qa.core.exceptions import DataValidationError
from policy_qa.integrations.langchain import index as lc_index
from tests.fakes import FakeLangChainEmbeddings


@pytest.fixture
def settings(
    tmp_path: Path, fixture_corpus_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Settings]:
    raw = tmp_path / "raw" / "corpus"
    raw.mkdir(parents=True)
    (tmp_path / "corpus").mkdir()
    shutil.copy(fixture_corpus_dir / "sources.csv", tmp_path / "corpus" / "sources.csv")
    for name in ("sample_report.pdf", "sample_speech.html"):
        shutil.copy(fixture_corpus_dir / name, raw / name)
    monkeypatch.setenv("POLICY_QA_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()


def test_pdf_pages_are_one_based_and_a_blank_page_shifts_nothing(settings: Settings) -> None:
    """Review Focus 3: page 2 is blank, so passages come from pages 1, 3 and 4."""
    passages = lc_index.split_documents(lc_index.load_documents(settings))
    report = [d for d in passages if d.metadata["doc_id"] == "sample_report"]
    assert {d.metadata["page"] for d in report} == {1, 3, 4}
    hospital = next(d for d in report if "Hospitals" in d.page_content)
    assert hospital.metadata["page"] == 3


def test_web_page_is_one_document_on_page_1_without_its_menu(settings: Settings) -> None:
    docs = [d for d in lc_index.load_documents(settings) if d.metadata["doc_id"] == "sample_speech"]
    assert [d.metadata["page"] for d in docs] == [1]
    assert "Latest News" not in docs[0].page_content


def test_long_pages_are_split_and_keep_their_page() -> None:
    from langchain_core.documents import Document

    text = " ".join(f"Sentence number {n} is here." for n in range(100))
    passages = lc_index.split_documents(
        [Document(page_content=text, metadata={"doc_id": "d", "page": 7})]
    )
    assert len(passages) > 1
    assert all(len(p.page_content) <= 500 and p.metadata["page"] == 7 for p in passages)
    assert [p.metadata["chunk_id"] for p in passages[:2]] == ["d:p7:lc0", "d:p7:lc1"]


def test_build_then_load_round_trip(settings: Settings) -> None:
    summary = lc_index.build_langchain_index(settings, FakeLangChainEmbeddings())
    store = lc_index.load_langchain_index(settings, FakeLangChainEmbeddings())
    assert (summary.documents, summary.pages) == (2, 5)
    assert len(lc_index.stored_passages(store)) == summary.chunks
    best, _ = store.similarity_search_with_score("hospitals new equipment", k=1)[0]
    assert (best.metadata["doc_id"], best.metadata["page"]) == ("sample_report", 3)


def test_no_index_yet(settings: Settings) -> None:
    with pytest.raises(
        DataValidationError, match="no LangChain index yet: run policy-qa index --langchain"
    ):
        lc_index.load_langchain_index(settings, FakeLangChainEmbeddings())


@pytest.mark.parametrize("change", ["document", "splitter", "model", "damaged"])
def test_out_of_date(settings: Settings, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """Review Focus 2: never search stale or damaged results."""
    lc_index.build_langchain_index(settings, FakeLangChainEmbeddings())
    if change == "document":
        (settings.raw_corpus_dir / "sample_speech.html").write_text("<p>New.</p>", encoding="utf-8")
    elif change == "splitter":
        monkeypatch.setattr(lc_index, "CHUNK_SIZE", 300)
    elif change == "model":
        settings = settings.model_copy(update={"embedding_model": "another/model"})
    else:
        (settings.index_dir / "langchain" / "store.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(
        DataValidationError,
        match="the LangChain index is out of date: run policy-qa index --langchain",
    ):
        lc_index.load_langchain_index(settings, FakeLangChainEmbeddings())


def test_refuses_a_file_that_does_not_match_its_checksum(
    settings: Settings, image_only_pdf_path: Path
) -> None:
    shutil.copy(image_only_pdf_path, settings.raw_corpus_dir / "sample_report.pdf")
    with pytest.raises(DataValidationError, match="does not match its checksum"):
        lc_index.build_langchain_index(settings, FakeLangChainEmbeddings())


def test_cli_index_langchain(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lc_index, "make_embeddings", lambda s: FakeLangChainEmbeddings())
    result = CliRunner().invoke(app, ["index", "--langchain"])
    assert result.exit_code == 0, result.output
    assert "Indexed 2 documents, 5 pages, " in result.output
    assert (settings.index_dir / "langchain" / "manifest.json").is_file()
    assert not (settings.index_dir / "manifest.json").exists()  # our own index is untouched
