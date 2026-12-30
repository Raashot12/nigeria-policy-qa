"""Read the golden question set (``data/eval/golden_qa.jsonl``) and check every entry.

Each line is one question with the document and page(s) where its answer is, plus a short
``evidence`` quote from that page so anyone can check the entry. An optional ``also`` lists other
places that state the same answer, for example
``"also": [{"doc_id": "mtef_fsp_2026_2028", "pages": [34]}]``. ``split`` says whether the
question is used while improving the system (``dev``) or kept back for one final check (``test``).
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from policy_qa.core.exceptions import DataValidationError
from policy_qa.ingest.corpus import SourceEntry

FIELDS = ("id", "question", "doc_id", "pages", "evidence", "split")
Split = Literal["dev", "test"]


@dataclass(frozen=True)
class GoldenQuestion:
    """One test question and where its answer is."""

    id: str
    question: str
    doc_id: str
    pages: tuple[int, ...]
    evidence: str
    split: Split
    also: tuple[tuple[str, tuple[int, ...]], ...] = ()  # other (doc_id, pages) with the answer
    answer: str = ""  # a short string a correct written answer must contain (part 2)


def load_golden(path: Path, sources: Sequence[SourceEntry]) -> list[GoldenQuestion]:
    """Read ``path`` and return its questions, in file order.

    Raises ``DataValidationError`` naming the line for: invalid JSON, a missing field, an empty
    question, a repeated ``id``, a ``doc_id`` that isn't in ``sources``, ``pages`` that is empty,
    not whole numbers, or outside the document's pages, and a ``split`` other than dev or test.
    Blank lines are ignored; a file with no questions is refused.
    """
    if not path.is_file():
        raise DataValidationError(f"File not found: {path}")
    page_counts = {entry.doc_id: entry.pages for entry in sources}

    questions: list[GoldenQuestion] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path.name} line {number}"
        question = _question(line, page_counts, where)
        if question.id in seen:
            raise DataValidationError(f"{where}: duplicate id {question.id}")
        seen.add(question.id)
        questions.append(question)

    if not questions:
        raise DataValidationError(f"{path.name} has no questions")
    return questions


def _question(line: str, page_counts: dict[str, int], where: str) -> GoldenQuestion:
    try:
        entry: Any = json.loads(line)
    except json.JSONDecodeError as error:
        raise DataValidationError(f"{where}: not valid JSON ({error.msg})") from None
    missing = [field for field in FIELDS if field not in entry]
    if missing:
        raise DataValidationError(f"{where}: missing field(s): {', '.join(missing)}")
    if not str(entry["question"]).strip():
        raise DataValidationError(f"{where}: the question is empty")

    doc_id = entry["doc_id"]
    pages = _pages(entry["pages"], doc_id, page_counts, where)
    also_entries = entry.get("also", [])
    if not isinstance(also_entries, list) or not all(
        isinstance(a, dict) and "doc_id" in a and "pages" in a for a in also_entries
    ):
        raise DataValidationError(f"{where}: also must be a list of {{doc_id, pages}} objects")
    also = tuple(
        (a["doc_id"], _pages(a["pages"], a["doc_id"], page_counts, where)) for a in also_entries
    )
    if entry["split"] not in ("dev", "test"):
        raise DataValidationError(f"{where}: split must be dev or test, not {entry['split']!r}")

    return GoldenQuestion(
        id=str(entry["id"]),
        question=str(entry["question"]),
        doc_id=doc_id,
        pages=pages,
        evidence=str(entry["evidence"]),
        split=cast(Split, entry["split"]),
        also=also,
        answer=str(entry.get("answer", "")),
    )


def _pages(pages: Any, doc_id: Any, page_counts: dict[str, int], where: str) -> tuple[int, ...]:
    """Check a document id and its list of pages; return the pages as a tuple."""
    if doc_id not in page_counts:
        raise DataValidationError(f"{where}: unknown doc_id {doc_id}")
    if not isinstance(pages, list) or not pages or not all(type(p) is int for p in pages):
        raise DataValidationError(f"{where}: pages must be a non-empty list of whole numbers")
    for page in pages:
        if not 1 <= page <= page_counts[doc_id]:
            raise DataValidationError(
                f"{where}: page {page} is outside {doc_id} ({page_counts[doc_id]} pages)"
            )
    return tuple(pages)


@dataclass(frozen=True)
class NotFoundQuestion:
    """A question the library cannot answer: the right reply is "Not found" (part 2)."""

    id: str
    question: str
    split: Split


def load_not_found(path: Path) -> list[NotFoundQuestion]:
    """Read the unanswerable questions (``data/eval/not_found.jsonl``), in file order.

    Each line has ``id`` (starting with ``n``, so it never clashes with a golden ``q`` id),
    ``question`` and ``split``. Raises ``DataValidationError`` naming the line for invalid JSON, a
    missing field, an empty question, a bad id or split, or a repeated id.
    """
    if not path.is_file():
        raise DataValidationError(f"File not found: {path}")
    questions: list[NotFoundQuestion] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path.name} line {number}"
        try:
            entry: Any = json.loads(line)
        except json.JSONDecodeError as error:
            raise DataValidationError(f"{where}: not valid JSON ({error.msg})") from None
        missing = [field for field in ("id", "question", "split") if field not in entry]
        if missing:
            raise DataValidationError(f"{where}: missing field(s): {', '.join(missing)}")
        if not str(entry["id"]).startswith("n"):
            raise DataValidationError(f"{where}: id must start with n, not {entry['id']!r}")
        if not str(entry["question"]).strip():
            raise DataValidationError(f"{where}: the question is empty")
        if entry["split"] not in ("dev", "test"):
            raise DataValidationError(f"{where}: split must be dev or test, not {entry['split']!r}")
        if entry["id"] in seen:
            raise DataValidationError(f"{where}: duplicate id {entry['id']}")
        seen.add(entry["id"])
        questions.append(
            NotFoundQuestion(str(entry["id"]), str(entry["question"]), cast(Split, entry["split"]))
        )
    return questions
