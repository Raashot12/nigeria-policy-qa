"""Tests for reading the document library's sources.csv (data/corpus/sources.csv)."""

from pathlib import Path

import pytest

from policy_qa.core.exceptions import DataValidationError
from policy_qa.ingest.corpus import SourceEntry, load_sources

HEADER = "doc_id,title,year,publisher,format,url,sha256,pages,fetched"
SHA = "a" * 64
GOOD = f"speech_2026,Budget speech 2026,2026,State House,html,https://x.gov.ng/s,{SHA},1,2026-12-29"


def write(tmp_path: Path, *lines: str) -> Path:
    p = tmp_path / "sources.csv"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_loads_fixture_sources(fixture_corpus_dir: Path) -> None:
    entries = load_sources(fixture_corpus_dir / "sources.csv")
    assert [e.doc_id for e in entries] == ["sample_report", "sample_speech"]
    report = entries[0]
    assert isinstance(report, SourceEntry)
    assert (report.format, report.pages, report.year) == ("pdf", 4, 2026)
    assert len(report.sha256) == 64


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="not found"):
        load_sources(tmp_path / "nope.csv")


def test_missing_column(tmp_path: Path) -> None:
    p = write(tmp_path, HEADER.replace(",fetched", ""), GOOD.rsplit(",", 1)[0])
    with pytest.raises(DataValidationError, match="missing column.*fetched"):
        load_sources(p)


def test_repeated_doc_id(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="duplicate doc_id speech_2026"):
        load_sources(write(tmp_path, HEADER, GOOD, GOOD))


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (GOOD.replace(",html,", ",docx,"), "format"),
        (GOOD.replace(SHA, "abc"), "sha256"),
        (GOOD.replace(f"{SHA},1,", f"{SHA},0,"), "pages"),
        (GOOD.replace(f"{SHA},1,", f"{SHA},two,"), "pages"),
        (GOOD.replace(",2026,State", ",twenty,State"), "year"),
        (GOOD.replace("speech_2026,", ","), "doc_id"),
    ],
)
def test_bad_values_name_the_problem_and_row(tmp_path: Path, bad: str, message: str) -> None:
    with pytest.raises(DataValidationError, match=rf"{message}.*row 2|row 2.*{message}"):
        load_sources(write(tmp_path, HEADER, bad))


def test_unrecorded_entries_allowed_when_asked(tmp_path: Path) -> None:
    """Before `fetch_corpus.py --record`, a new row has no checksum or page count yet."""
    p = write(tmp_path, HEADER, GOOD.replace(f"{SHA},1,", ",,"))
    with pytest.raises(DataValidationError, match="sha256"):
        load_sources(p)
    (entry,) = load_sources(p, require_checksums=False)
    assert (entry.sha256, entry.pages) == ("", 0)


def test_no_rows(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="no rows"):
        load_sources(write(tmp_path, HEADER))
