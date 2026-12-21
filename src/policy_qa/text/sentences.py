"""Split text into sentences, each one a ``Chunk`` that points back to where it came from."""

import re

from policy_qa.core.models import Chunk

# Words that end with a full stop but do NOT end a sentence ("Hon. Speaker", "Dr. Okafor").
# Stored lowercase and without the final full stop, so "Hon." is looked up as "hon".
ABBREVIATIONS: frozenset[str] = frozenset(
    {"mr", "mrs", "ms", "dr", "hon", "no", "vs", "etc", "e.g", "i.e"}
)

# A possible sentence end: ".", "!" or "?" followed by whitespace, or a blank line.
BOUNDARY = re.compile(r"[.!?](?=\s)|\n\s*\n")


def split_sentences(text: str, doc_id: str) -> list[Chunk]:
    """Split ``text`` into sentences and return them as ``Chunk`` objects, in order.

    - ``chunk_id`` is ``f"{doc_id}:s{i}"``, numbered from 0.
    - ``text[chunk.start_char:chunk.end_char] == chunk.text``, and ``chunk.text`` has no
      spaces or newlines at either end.
    - A sentence ends at ``.``, ``!`` or ``?`` followed by whitespace, EXCEPT when the word
      before the ``.`` is in ``ABBREVIATIONS`` (``"Hon."``) or the ``.`` sits between digits
      (``"N3.5"``).
    - A blank line (``\\n\\n``) also ends a sentence, so a heading becomes its own chunk.
      A single ``\\n`` does not.
    - Empty or whitespace-only text gives ``[]``.
    """
    chunks: list[Chunk] = []
    start = 0  # where the current sentence begins

    for match in BOUNDARY.finditer(text):
        # A full stop after an abbreviation ("Hon.") does not end the sentence.
        if match.group() == "." and _ends_with_abbreviation(text, match.start()):
            continue
        _add_chunk(chunks, text, start, match.end(), doc_id)
        start = match.end()

    # Whatever comes after the last boundary is the final sentence.
    _add_chunk(chunks, text, start, len(text), doc_id)
    return chunks


def _add_chunk(chunks: list[Chunk], text: str, start: int, end: int, doc_id: str) -> None:
    """Append ``text[start:end]`` as a Chunk, without surrounding whitespace, unless empty."""
    span = text[start:end]
    sentence = span.strip()
    if not sentence:
        return
    chunk_start = start + (len(span) - len(span.lstrip()))
    chunks.append(
        Chunk(
            chunk_id=f"{doc_id}:s{len(chunks)}",
            doc_id=doc_id,
            text=sentence,
            start_char=chunk_start,
            end_char=chunk_start + len(sentence),
        )
    )


def _ends_with_abbreviation(text: str, dot: int) -> bool:
    """True if the word just before position ``dot`` is in ``ABBREVIATIONS``."""
    word_start = max(text.rfind(" ", 0, dot), text.rfind("\n", 0, dot)) + 1
    return text[word_start:dot].lower() in ABBREVIATIONS
