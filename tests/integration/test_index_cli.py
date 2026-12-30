"""End-to-end tests of `policy-qa index` and `policy-qa find` on the two-document fixture library.

Each test builds a data folder in tmp_path (corpus/sources.csv plus raw/corpus/<files>), points
POLICY_QA_DATA_DIR at it, and swaps the real embedding model for FakeEmbedder, so nothing is
downloaded.
"""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from policy_qa import pipeline
from policy_qa.cli import app
from policy_qa.config import get_settings
from tests.fakes import FakeEmbedder

runner = CliRunner()


@pytest.fixture
def data_dir(
    tmp_path: Path, fixture_corpus_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    (tmp_path / "corpus").mkdir()
    raw = tmp_path / "raw" / "corpus"
    raw.mkdir(parents=True)
    shutil.copy(fixture_corpus_dir / "sources.csv", tmp_path / "corpus" / "sources.csv")
    for name in ("sample_report.pdf", "sample_speech.html"):
        shutil.copy(fixture_corpus_dir / name, raw / name)
    monkeypatch.setenv("POLICY_QA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(pipeline, "make_embedder", lambda settings: FakeEmbedder())
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def index_ok() -> str:
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 0, result.output
    return result.output


def find(*args: str) -> tuple[int, str]:
    result = runner.invoke(app, ["find", *args])
    return result.exit_code, result.output


def test_index_reports_what_it_read(data_dir: Path) -> None:
    assert "Indexed 2 documents, 5 pages, " in index_ok()
    for name in ("vectors.npy", "ids.json", "chunks.jsonl", "manifest.json"):
        assert (data_dir / "index" / name).is_file()


def test_index_then_find(data_dir: Path) -> None:
    index_ok()
    code, output = find("hospitals new equipment")
    assert code == 0, output
    first = output.splitlines()[0]
    assert first.startswith("1. (") and first.endswith("Sample budget report, page 3")


def test_find_shows_the_passage_indented(data_dir: Path) -> None:
    index_ok()
    passage = find("hospitals new equipment", "--k", "1")[1].splitlines()[1:]
    assert passage[-1] == ""  # a blank line after each result
    assert all(line.startswith("   ") and len(line) <= 96 for line in passage[:-1])
    assert "Hospitals will receive new equipment." in " ".join(line.strip() for line in passage)


def test_find_k_limits_results(data_dir: Path) -> None:
    index_ok()
    output = find("budget", "--k", "2")[1]
    assert [line[:3] for line in output.splitlines() if line[:1].isdigit()] == ["1. ", "2. "]


def test_find_keyword_backend(data_dir: Path) -> None:
    index_ok()
    code, output = find("bridges", "--keyword")
    assert code == 0, output
    assert output.splitlines()[0].endswith("Sample budget report, page 4")


def test_find_keyword_no_match(data_dir: Path) -> None:
    index_ok()
    assert find("submarines", "--keyword")[1].strip() == "No matches for: submarines"


def test_find_web_page_shows_web_page(data_dir: Path) -> None:
    index_ok()
    first = find("security spending farmers")[1].splitlines()[0]
    assert first.endswith("Sample budget speech, web page")


def test_find_before_index(data_dir: Path) -> None:
    """Review Focus 1."""
    code, output = find("schools")
    assert code == 1
    assert output.strip() == "Error: no index yet: run policy-qa index"


def test_index_out_of_date_after_setting_change(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review Focus 2: a chunk setting changed after indexing."""
    index_ok()
    monkeypatch.setenv("POLICY_QA_CHUNK_MAX_WORDS", "30")
    get_settings.cache_clear()
    code, output = find("schools")
    assert code == 1
    assert output.strip() == "Error: the index is out of date: run policy-qa index"


def test_index_out_of_date_after_document_change(data_dir: Path) -> None:
    """Review Focus 2: a document was replaced (its recorded checksum changed)."""
    index_ok()
    sources = data_dir / "corpus" / "sources.csv"
    text = sources.read_text(encoding="utf-8").splitlines()
    sha = text[1].split(",")[6]
    sources.write_text("\n".join([text[0], text[1].replace(sha, "f" * 64), *text[2:]]) + "\n")
    code, output = find("schools")
    assert code == 1 and "out of date" in output


@pytest.mark.parametrize("extra", [[], ["--keyword"]])
@pytest.mark.parametrize("query", ["???", "   "])
def test_find_empty_query_both_backends(data_dir: Path, query: str, extra: list[str]) -> None:
    """Review Focus 4."""
    index_ok()
    code, output = find(query, *extra)
    assert code == 1 and output.startswith("Error:") and "Traceback" not in output


@pytest.mark.parametrize("extra", [[], ["--keyword"]])
def test_find_k_zero(data_dir: Path, extra: list[str]) -> None:
    index_ok()
    code, output = find("schools", "--k", "0", *extra)
    assert code == 1 and output.startswith("Error:")


def test_find_output_is_ascii(data_dir: Path) -> None:
    """Review Focus 5: the web page's naira sign, curly quotes and en dash print as ASCII."""
    index_ok()
    output = find("budget infrastructure roads rail", "--k", "5")[1]
    assert output.isascii()
    assert (
        "N3.5 trillion" in output and '"critical"' in output and "infrastructure - roads" in output
    )


def test_index_missing_document_file(data_dir: Path) -> None:
    (data_dir / "raw" / "corpus" / "sample_report.pdf").unlink()
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 1
    assert result.output.splitlines()[-1].startswith("Error: File not found")


def test_passage_headers_are_part_of_what_is_embedded(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each passage is embedded with its document's title (sources.csv), so years count."""
    seen: list[str] = []

    class Recording(FakeEmbedder):
        def embed(self, texts):  # type: ignore[no-untyped-def]
            seen.extend(texts)
            return super().embed(texts)

    monkeypatch.setattr(pipeline, "make_embedder", lambda settings: Recording())
    monkeypatch.setenv("POLICY_QA_PASSAGE_HEADERS", "true")
    get_settings.cache_clear()
    index_ok()
    assert seen and all(
        text.startswith(("Sample budget report\n", "Sample budget speech\n")) for text in seen
    )


def test_index_out_of_date_after_header_setting_change(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_ok()
    monkeypatch.setenv("POLICY_QA_PASSAGE_HEADERS", "true")
    get_settings.cache_clear()
    assert "out of date" in find("schools")[1]


# --- final review: the index must match the files actually on disk -----------------------------


def test_index_refuses_a_file_that_does_not_match_its_checksum(
    data_dir: Path, image_only_pdf_path: Path
) -> None:
    shutil.copy(image_only_pdf_path, data_dir / "raw" / "corpus" / "sample_report.pdf")
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 1
    assert result.output.splitlines()[-1] == (
        "Error: sample_report.pdf does not match its checksum in sources.csv: "
        "run scripts/fetch_corpus.py"
    )


def test_index_out_of_date_after_a_file_is_replaced(data_dir: Path) -> None:
    """Review Focus 2: the file itself changed, while sources.csv stayed the same."""
    index_ok()
    (data_dir / "raw" / "corpus" / "sample_speech.html").write_text(
        "<p>A different speech.</p>", encoding="utf-8"
    )
    code, output = find("schools")
    assert code == 1 and "out of date" in output


def test_index_out_of_date_after_a_title_change_with_headers(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With passage headers on, the titles are embedded, so changing one changes the index."""
    monkeypatch.setenv("POLICY_QA_PASSAGE_HEADERS", "true")
    get_settings.cache_clear()
    index_ok()
    sources = data_dir / "corpus" / "sources.csv"
    sources.write_text(
        sources.read_text(encoding="utf-8").replace("Sample budget report", "Renamed report"),
        encoding="utf-8",
    )
    assert "out of date" in find("schools")[1]


def test_index_without_its_files_still_works(data_dir: Path) -> None:
    """A copy of the index can be searched without the documents (as the Stage 4 app will)."""
    index_ok()
    shutil.rmtree(data_dir / "raw" / "corpus")
    assert find("hospitals new equipment")[0] == 0


@pytest.mark.parametrize("damage", ["delete chunks", "corrupt manifest", "drop a vector"])
def test_damaged_index_is_out_of_date_not_a_traceback(data_dir: Path, damage: str) -> None:
    index_ok()
    index_dir = data_dir / "index"
    if damage == "delete chunks":
        (index_dir / "chunks.jsonl").unlink()
    elif damage == "corrupt manifest":
        (index_dir / "manifest.json").write_text("{not json", encoding="utf-8")
    else:
        ids = json.loads((index_dir / "ids.json").read_text(encoding="utf-8"))
        (index_dir / "ids.json").write_text(json.dumps(ids[:-1]), encoding="utf-8")
    code, output = find("schools")
    assert code == 1
    assert output.strip() == "Error: the index is out of date: run policy-qa index"


def test_model_that_cannot_load_is_an_error_not_a_traceback(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from policy_qa.core.exceptions import ModelLoadError

    index_ok()

    class Broken(FakeEmbedder):
        def embed(self, texts):  # type: ignore[no-untyped-def]
            raise ModelLoadError("could not load the embedding model 'x'")

    monkeypatch.setattr(pipeline, "make_embedder", lambda settings: Broken())
    code, output = find("schools")
    assert code == 1 and output.startswith("Error: could not load the embedding model")


# --- hybrid search: choosing the method ---------------------------------------------------------


def test_find_method_bm25_and_hybrid(data_dir: Path) -> None:
    index_ok()
    first = find("bridges repaired", "--method", "bm25")[1].splitlines()[0]
    assert "Sample budget report, page 4" in first and "[bm25 matched: bridges, repaired]" in first
    first = find("bridges repaired", "--method", "hybrid")[1].splitlines()[0]
    assert "Sample budget report, page 4" in first and "bm25 #1" in first


def test_find_method_keyword_matches_the_old_flag(data_dir: Path) -> None:
    index_ok()
    assert find("bridges", "--method", "keyword")[1] == find("bridges", "--keyword")[1]


def test_find_bad_method(data_dir: Path) -> None:
    index_ok()
    code, output = find("bridges", "--method", "fuzzy")
    assert code == 1 and output.startswith("Error:")


@pytest.mark.parametrize("method", ["semantic", "keyword", "bm25", "hybrid"])
def test_find_question_without_words_errors_for_every_method(data_dir: Path, method: str) -> None:
    """Review Focus 2."""
    index_ok()
    code, output = find("???", "--method", method)
    assert code == 1 and output.startswith("Error:")
