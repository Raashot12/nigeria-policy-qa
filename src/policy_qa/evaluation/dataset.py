"""Read the golden question set (``data/eval/golden_qa.jsonl``) and check every entry.

Each line is one question with the document and page(s) where its answer is, plus a short
``evidence`` quote from that page so anyone can check the entry. ``split`` says whether the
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
    if doc_id not in page_counts:
        raise DataValidationError(f"{where}: unknown doc_id {doc_id}")
    pages = entry["pages"]
    if not pages or not all(type(page) is int for page in pages):
        raise DataValidationError(f"{where}: pages must be a non-empty list of whole numbers")
    for page in pages:
        if not 1 <= page <= page_counts[doc_id]:
            raise DataValidationError(
                f"{where}: page {page} is outside {doc_id} ({page_counts[doc_id]} pages)"
            )
    if entry["split"] not in ("dev", "test"):
        raise DataValidationError(f"{where}: split must be dev or test, not {entry['split']!r}")

    return GoldenQuestion(
        id=str(entry["id"]),
        question=str(entry["question"]),
        doc_id=doc_id,
        pages=tuple(pages),
        evidence=str(entry["evidence"]),
        split=cast(Split, entry["split"]),
    )
