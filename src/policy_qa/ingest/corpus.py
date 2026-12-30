"""Read the document library's list of sources (``data/corpus/sources.csv``) and check it.

Each row says where one document came from, so every search result can be traced back to an
official URL, and its checksum proves the file on disk is the one that was recorded.
"""

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from policy_qa.core.exceptions import DataValidationError

SOURCE_COLUMNS = (
    "doc_id",
    "title",
    "year",
    "publisher",
    "format",
    "url",
    "sha256",
    "pages",
    "fetched",
)
FORMATS = ("pdf", "html")
SHA256 = re.compile(r"[0-9a-f]{64}")

Format = Literal["pdf", "html"]


@dataclass(frozen=True)
class SourceEntry:
    """One document in the library. ``pages`` is 1 for a web page."""

    doc_id: str
    title: str
    year: int
    publisher: str
    format: Format
    url: str
    sha256: str
    pages: int
    fetched: str

    @property
    def filename(self) -> str:
        """The file's name in the raw corpus folder, e.g. ``budget_speech_2026.pdf``."""
        return f"{self.doc_id}.{self.format}"


def load_sources(path: Path, *, require_checksums: bool = True) -> list[SourceEntry]:
    """Read ``sources.csv`` and return its rows, in file order.

    Raises ``DataValidationError`` naming the problem (and the row, counting the header as row 1)
    for a missing file or column, no rows, an empty ``doc_id``, a repeated ``doc_id``, a ``year``
    that isn't a whole number, a ``format`` other than pdf or html, a ``sha256`` that isn't 64
    lowercase hex characters, or ``pages`` below 1. With ``require_checksums=False`` (used by
    ``scripts/fetch_corpus.py --record``) an empty ``sha256`` and ``pages`` are allowed, and
    ``pages`` is then 0.
    """
    if not path.is_file():
        raise DataValidationError(f"File not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in SOURCE_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise DataValidationError(f"{path.name}: missing column(s): {', '.join(missing)}")
        rows = [{k: (v or "").strip() for k, v in row.items() if k} for row in reader]
    if not rows:
        raise DataValidationError(f"{path.name} has no rows")

    entries: list[SourceEntry] = []
    seen: set[str] = set()
    for number, row in enumerate(rows, start=2):
        entry = _entry(row, require_checksums, f"{path.name} row {number}")
        if entry.doc_id in seen:
            raise DataValidationError(f"{path.name} row {number}: duplicate doc_id {entry.doc_id}")
        seen.add(entry.doc_id)
        entries.append(entry)
    return entries


def _entry(row: dict[str, str], require_checksums: bool, where: str) -> SourceEntry:
    if not row["doc_id"]:
        raise DataValidationError(f"{where}: doc_id is empty")
    if not row["year"].isdigit():
        raise DataValidationError(f"{where}: year {row['year']!r} is not a whole number")
    if row["format"] not in FORMATS:
        raise DataValidationError(f"{where}: format must be pdf or html, not {row['format']!r}")

    unrecorded = not require_checksums and not row["sha256"] and not row["pages"]
    if not unrecorded:
        if not SHA256.fullmatch(row["sha256"]):
            raise DataValidationError(f"{where}: sha256 must be 64 hex characters")
        if not row["pages"].isdigit() or int(row["pages"]) < 1:
            raise DataValidationError(f"{where}: pages must be a whole number of at least 1")

    return SourceEntry(
        doc_id=row["doc_id"],
        title=row["title"],
        year=int(row["year"]),
        publisher=row["publisher"],
        format=cast(Format, row["format"]),
        url=row["url"],
        sha256=row["sha256"],
        pages=int(row["pages"]) if row["pages"] else 0,
        fetched=row["fetched"],
    )


def file_sha256(path: Path) -> str:
    """The file's checksum, to compare with the one recorded in ``sources.csv``."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
