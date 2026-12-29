"""Stand-ins for slow or networked components, used only by tests.

``FakeEmbedder`` satisfies the ``Embedder`` protocol without a model download: every word is
hashed to one position of the vector, so texts that share words get similar vectors. That is
enough to test the wiring of semantic search quickly and the same way every time.
"""

import zlib
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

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
