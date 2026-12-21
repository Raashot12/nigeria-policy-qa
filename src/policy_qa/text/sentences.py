"""Split text into sentences, each one a ``Chunk`` that points back to where it came from."""

import re

from policy_qa.core.models import Chunk

# Words that end with a full stop but do NOT end a sentence ("Hon. Speaker", "Dr. Okafor").
# Stored lowercase and without the final full stop, so "Hon." is looked up as "hon".
# The second line holds titles common in Nigerian government documents ("Rt. Hon.", "Sen.").
ABBREVIATIONS: frozenset[str] = frozenset(
    {"mr", "mrs", "ms", "dr", "hon", "no", "vs", "etc", "e.g", "i.e"}
    | {"rt", "sen", "prof", "gen", "gov", "govt", "fed", "engr", "alh"}
)

# A list marker at the start of a line, then a space: "22. ", "1) ", "B. ", "- " or "• ".
LIST_MARKER = r"(?:\d+[.)]|[A-Z]\.|[-\u2022])[ \t]"

# A possible sentence end: ".", "!" or "?" followed by whitespace; a blank line; or a line
# break right before a list marker (so every numbered paragraph or list item starts a chunk).
BOUNDARY = re.compile(rf"[.!?](?=\s)|\n\s*\n|\n(?=[ \t]*{LIST_MARKER})")


def split_sentences(text: str, doc_id: str) -> list[Chunk]:
    """Split ``text`` into sentences and return them as ``Chunk`` objects, in order.

    - ``chunk_id`` is ``f"{doc_id}:s{i}"``, numbered from 0.
    - ``text[chunk.start_char:chunk.end_char] == chunk.text``, and ``chunk.text`` has no
      spaces or newlines at either end.
    - A sentence ends at ``.``, ``!`` or ``?`` followed by whitespace, EXCEPT when the word
      before the ``.`` is in ``ABBREVIATIONS`` (``"Hon."``) or the ``.`` sits between digits
      (``"N3.5"``).
    - A blank line (``\\n\\n``) also ends a sentence, so a heading becomes its own chunk.
      A single ``\\n`` does not, unless the next line starts with a list marker
      (``"22. "``, ``"1) "``, ``"B. "``, ``"- "``): then that line starts a new chunk, and the
      marker's own full stop is not a sentence end.
    - Empty or whitespace-only text gives ``[]``.
    """
    chunks: list[Chunk] = []
    start = 0  # where the current sentence begins

    for match in BOUNDARY.finditer(text):
        # A full stop after an abbreviation ("Hon.") or in a list marker ("22.") is not an end.
        if match.group() == "." and (
            _ends_with_abbreviation(text, match.start()) or _is_list_marker(text, match.start())
        ):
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


def _is_list_marker(text: str, dot: int) -> bool:
    """True if the full stop at ``dot`` closes a list marker that starts its line ("22.", "B.")."""
    line_start = text.rfind("\n", 0, dot) + 1
    marker = text[line_start:dot].strip()
    return marker.isdigit() or (len(marker) == 1 and marker.isupper())
