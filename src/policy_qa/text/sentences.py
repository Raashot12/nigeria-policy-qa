"""Split text into sentences, each one a ``Chunk`` that points back to where it came from.

YOUR TASK (Stage 1, Task 5): implement ``split_sentences`` until every test in
``tests/unit/text/test_sentences.py`` passes. Run them with:

    uv run pytest tests/unit/text/test_sentences.py -v
"""

from policy_qa.core.models import Chunk

# Words that end with a full stop but do NOT end a sentence ("Hon. Speaker", "Dr. Okafor").
# Stored lowercase and without the final full stop, so "Hon." is looked up as "hon".
ABBREVIATIONS: frozenset[str] = frozenset(
    {"mr", "mrs", "ms", "dr", "hon", "no", "vs", "etc", "e.g", "i.e"}
)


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
    raise NotImplementedError("Task 5: implement split_sentences")
