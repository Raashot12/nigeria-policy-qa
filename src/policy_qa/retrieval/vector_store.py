"""A tiny vector store: keep vectors in one NumPy matrix and find the closest ones to a query.

Each stored vector has an id (a chunk id). Because every vector has length 1, the dot product of
two vectors is their cosine similarity: 1.0 means "pointing the same way" (same meaning), 0.0
means unrelated. One matrix multiplication (``matrix @ query``) scores every stored vector at once.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from policy_qa.core.exceptions import DataValidationError, QueryError

VECTORS_FILE = "vectors.npy"
IDS_FILE = "ids.json"


class NumpyVectorStore:
    """Vectors in a ``(n, dim)`` float32 matrix, with one id per row, in the order added."""

    def __init__(self) -> None:
        self._matrix: npt.NDArray[np.float32] | None = None  # None until the first add
        self._ids: list[str] = []

    @property
    def ids(self) -> tuple[str, ...]:
        """The stored ids, in the order they were added."""
        return tuple(self._ids)

    def __len__(self) -> int:
        """How many vectors are stored."""
        return len(self._ids)

    def add(self, vectors: npt.NDArray[np.float32], ids: Sequence[str]) -> None:
        """Append ``vectors`` (one row per id) to the store.

        Raises ``ValueError`` if ``vectors`` isn't 2-D ("2-D"), if there isn't exactly one id per
        row ("ids"), if the rows' length differs from the vectors added before ("dimension"), or
        if an id repeats, within ``ids`` or against ids already stored ("duplicate").
        """
        if vectors.ndim != 2:
            raise ValueError(f"vectors must be 2-D (one row per id), got {vectors.ndim}-D")
        if len(ids) != len(vectors):
            raise ValueError(f"one id per vector: {len(vectors)} vectors but {len(ids)} ids")
        if self._matrix is not None and vectors.shape[1] != self._matrix.shape[1]:
            raise ValueError(
                f"vector dimension {vectors.shape[1]} differs from {self._matrix.shape[1]} before"
            )
        if len(set(ids)) != len(ids) or set(ids) & set(self._ids):
            raise ValueError("duplicate id: every vector needs its own id")

        rows = vectors.astype(np.float32)
        self._matrix = rows if self._matrix is None else np.vstack([self._matrix, rows])
        self._ids.extend(ids)

    def search(self, query_vector: npt.NDArray[np.float32], k: int) -> list[tuple[str, float]]:
        """Return the ``k`` best ``(id, score)`` pairs, highest score first.

        ``score`` is the dot product of the stored vector with ``query_vector``, as a plain Python
        ``float``. Equal scores keep the order the vectors were added in. An empty store gives
        ``[]``. Raises ``QueryError`` if ``k < 1``.
        """
        if k < 1:
            raise QueryError(f"k must be at least 1, got {k}")
        if self._matrix is None:
            return []

        scores = self._matrix @ query_vector  # one dot product per stored row
        order = np.argsort(-scores, kind="stable")[:k]  # row numbers, best score first
        return [(self._ids[i], float(scores[i])) for i in order]

    def save(self, directory: Path) -> None:
        """Write the matrix to ``directory/vectors.npy`` and the ids to ``directory/ids.json``."""
        matrix = self._matrix if self._matrix is not None else np.zeros((0, 0), dtype=np.float32)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / VECTORS_FILE, matrix)
        (directory / IDS_FILE).write_text(json.dumps(self._ids), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "NumpyVectorStore":
        """Read a store written by ``save``. Raises ``DataValidationError`` if a file is missing."""
        vectors_path, ids_path = directory / VECTORS_FILE, directory / IDS_FILE
        if not vectors_path.is_file() or not ids_path.is_file():
            raise DataValidationError(f"no saved vector store in {directory}")

        store = cls()
        store._ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if store._ids:
            store._matrix = np.load(vectors_path).astype(np.float32)
        return store
