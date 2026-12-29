"""A tiny vector store: keep vectors in one NumPy matrix and find the closest ones to a query.

Each stored vector has an id (a chunk id). Because every vector has length 1, the dot product of
two vectors is their cosine similarity: 1.0 means "pointing the same way" (same meaning), 0.0
means unrelated. One matrix multiplication (``matrix @ query``) scores every stored vector at once.
"""

import json  # noqa: F401  (you will need it)
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from policy_qa.core.exceptions import DataValidationError, QueryError  # noqa: F401  (you will need them)

VECTORS_FILE = "vectors.npy"
IDS_FILE = "ids.json"


class NumpyVectorStore:
    """Vectors in a ``(n, dim)`` float32 matrix, with one id per row, in the order added."""

    def __init__(self) -> None:
        self._matrix: npt.NDArray[np.float32] | None = None  # None until the first add
        self._ids: list[str] = []

    def __len__(self) -> int:
        """How many vectors are stored."""
        raise NotImplementedError("YOUR TASK (Stage 3, Task 6): implement __len__")

    def add(self, vectors: npt.NDArray[np.float32], ids: Sequence[str]) -> None:
        """Append ``vectors`` (one row per id) to the store.

        Raises ``ValueError`` if ``vectors`` isn't 2-D ("2-D"), if there isn't exactly one id per
        row ("ids"), if the rows' length differs from the vectors added before ("dimension"), or
        if an id repeats, within ``ids`` or against ids already stored ("duplicate").
        """
        raise NotImplementedError("YOUR TASK (Stage 3, Task 6): implement add")

    def search(self, query_vector: npt.NDArray[np.float32], k: int) -> list[tuple[str, float]]:
        """Return the ``k`` best ``(id, score)`` pairs, highest score first.

        ``score`` is the dot product of the stored vector with ``query_vector``, as a plain Python
        ``float``. Equal scores keep the order the vectors were added in. An empty store gives
        ``[]``. Raises ``QueryError`` if ``k < 1``.
        """
        raise NotImplementedError("YOUR TASK (Stage 3, Task 6): implement search")

    def save(self, directory: Path) -> None:
        """Write the matrix to ``directory/vectors.npy`` and the ids to ``directory/ids.json``."""
        raise NotImplementedError("YOUR TASK (Stage 3, Task 6): implement save")

    @classmethod
    def load(cls, directory: Path) -> "NumpyVectorStore":
        """Read a store written by ``save``. Raises ``DataValidationError`` if a file is missing."""
        raise NotImplementedError("YOUR TASK (Stage 3, Task 6): implement load")
