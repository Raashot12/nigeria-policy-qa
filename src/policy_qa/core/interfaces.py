"""The "slots" that components plug into.

A ``Protocol`` describes which methods an object must have, without forcing it to inherit from
anything. Any class with matching methods fits the slot. This is what lets Stage 3's
``SemanticRetriever`` replace Stage 1's ``KeywordRetriever`` without changing the pipeline,
the CLI or the app.

``@runtime_checkable`` lets tests check ``isinstance(obj, Retriever)``.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from policy_qa.core.models import Chunk, Document, SearchHit


@runtime_checkable
class Loader(Protocol):
    """Turns a file on disk into a ``Document``."""

    def load(self, path: Path) -> Document:
        """Read ``path`` and return its contents as a ``Document``."""
        ...


@runtime_checkable
class Retriever(Protocol):
    """Finds the chunks most relevant to a query.

    Usage is always two steps: ``index`` the chunks once, then ``search`` as many times as needed.
    """

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Prepare ``chunks`` for searching, replacing anything indexed before."""
        ...

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` hits, best first."""
        ...


@runtime_checkable
class Embedder(Protocol):
    """Turns texts into vectors ("embeddings") whose closeness reflects closeness in meaning.

    ``embed`` returns a ``float32`` array of shape ``(len(texts), dim)``. Every row has length 1
    (it is "normalised"), so the similarity of two texts is simply the dot product of their rows.
    """

    def embed(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        """Return one normalised vector per text, in the same order."""
        ...


@runtime_checkable
class LLMClient(Protocol):
    """A language model that turns a prompt into text (the answer writer in Stage 3 part 2)."""

    def generate(self, prompt: str, *, max_tokens: int) -> str:
        """Return the model's reply to ``prompt``, using at most ``max_tokens`` output tokens."""
        ...
