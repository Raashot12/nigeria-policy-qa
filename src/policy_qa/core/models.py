"""Shared data types that every part of the project passes around.

They are frozen dataclasses: once created they cannot be changed. That makes them safe to
share between components and easy to compare in tests (two equal objects are ``==``).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Page:
    """One page of a document.

    We keep page numbers from the very start, because Stage 3 answers must cite the page
    that a fact came from. Plain-text files count as a single page (number 1).
    """

    number: int
    text: str


@dataclass(frozen=True)
class Document:
    """A file that has been loaded into memory.

    ``doc_id`` is a short, stable name for the document (for example ``"budget_speech_2026"``).
    ``source`` records where it came from (a path or URL), so every result can be traced back.
    """

    doc_id: str
    source: str
    text: str
    pages: tuple[Page, ...] = ()
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A piece of a document that search can return: a sentence in Stage 1, a passage in Stage 3.

    ``start_char`` and ``end_char`` are the chunk's exact position in the text it was cut from,
    so ``text[start_char:end_char] == chunk.text``. That makes every search result traceable
    to precisely where it appears.
    """

    chunk_id: str
    doc_id: str
    text: str
    start_char: int
    end_char: int
    page: int | None = None

    def __post_init__(self) -> None:
        if self.start_char < 0 or self.end_char < self.start_char:
            raise ValueError(
                f"Invalid chunk offsets for {self.chunk_id!r}: "
                f"start_char={self.start_char}, end_char={self.end_char}"
            )


@dataclass(frozen=True)
class SearchHit:
    """One search result: the chunk found, how well it matched, and *why* it matched.

    ``explanation`` is a human-readable reason (for example ``"matched: education, inflation"``),
    so results are never a black box.
    """

    chunk: Chunk
    score: float
    explanation: str
