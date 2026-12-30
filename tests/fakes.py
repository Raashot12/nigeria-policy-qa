"""Stand-ins for slow, networked or paid components, used only by tests.

``FakeEmbedder`` satisfies the ``Embedder`` protocol without a model download: every word is
hashed to one position of the vector, so texts that share words get similar vectors. That is
enough to test the wiring of semantic search quickly and the same way every time.
"""

import zlib
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from policy_qa.core.exceptions import LLMError
from policy_qa.text.stats import tokenize


class FakeEmbedder:
    """A deterministic "bag of words" embedder: fast, offline, and good enough for tests."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in tokenize(text):
                vectors[row, zlib.crc32(word.encode()) % self.dim] += 1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # A text with no words stays a zero row (it cannot be normalised).
        return np.divide(vectors, norms, out=vectors, where=norms > 0)


class FakeLLM:
    """A scripted language model: no network, no cost, and it remembers every prompt it got.

    ``replies`` is either a fixed reply or a function from the prompt to the reply. With ``error``,
    every call raises that error instead (to test how failures are reported).
    """

    def __init__(
        self, replies: str | Callable[[str], str] = "", *, error: LLMError | None = None
    ) -> None:
        self._replies = replies
        self._error = error
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, max_tokens: int) -> str:
        self.prompts.append(prompt)
        if self._error is not None:
            raise self._error
        return self._replies(prompt) if callable(self._replies) else self._replies


class FakeLangChainEmbeddings:
    """``FakeEmbedder`` with the two methods LangChain's vector stores call. It needs no LangChain
    import, so this file also loads when the optional extra isn't installed."""

    def __init__(self) -> None:
        self._embedder = FakeEmbedder()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in row] for row in self._embedder.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
