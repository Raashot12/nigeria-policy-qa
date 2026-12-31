"""Example questions with saved answers, so a visitor sees a cited answer at once and for free.

``scripts/build_examples.py`` makes the file from answers paid for in earlier evaluations. Only
the ids of the cited passages are saved: their text comes from the index, so an example can never
quote something the library doesn't say.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from policy_qa.core.exceptions import DataValidationError
from policy_qa.core.models import Answer, Citation
from policy_qa.pipeline import LoadedIndex


@dataclass(frozen=True)
class Example:
    """A button's words, and the saved answer it shows."""

    label: str
    answer: Answer


def load_examples(path: Path, index: LoadedIndex) -> tuple[Example, ...]:
    """Read the examples and look up every cited passage in ``index``.

    Raises ``DataValidationError`` if the file is missing or damaged, or cites a passage that is no
    longer in the index (the index was rebuilt: run ``scripts/build_examples.py`` again).
    """
    chunks = {chunk.chunk_id: chunk for chunk in index.chunks}
    examples = []
    try:
        for row in json.loads(path.read_text(encoding="utf-8")):
            citations = []
            for cited in row["citations"]:
                chunk = chunks[cited["chunk_id"]]
                citations.append(Citation(cited["number"], chunk.doc_id, chunk.page, chunk.text))
            answer = Answer(row["question"], row["text"], tuple(citations), (), "answered")
            examples.append(Example(row["label"], answer))
    except (OSError, ValueError, TypeError, KeyError):
        raise DataValidationError(
            f"{path.name} is missing, damaged or older than the index: run scripts/build_examples.py"
        ) from None
    return tuple(examples)
