"""Spec tests for NumpyVectorStore. Together, they define "correct" for Stage 3 part 1, Task 6.

The vectors are tiny and hand-made, so every score can be worked out on paper. They have length 1
("unit vectors"), like the ones an Embedder returns, so their dot product is their similarity:
    a = [1, 0]      b = [0, 1]      c = [0.6, 0.8]
    query [1, 0]:  a -> 1*1 + 0*0 = 1.0    b -> 0.0    c -> 1*0.6 + 0*0.8 = 0.6
"""

from pathlib import Path

import numpy as np
import pytest

from policy_qa.core.exceptions import DataValidationError, QueryError
from policy_qa.retrieval.vector_store import NumpyVectorStore

A, B, C = [1.0, 0.0], [0.0, 1.0], [0.6, 0.8]


def vectors(*rows: list[float]) -> np.ndarray:
    return np.array(rows, dtype=np.float32)


@pytest.fixture
def store() -> NumpyVectorStore:
    s = NumpyVectorStore()
    s.add(vectors(A, B, C), ["a", "b", "c"])
    return s


def test_search_scores_by_dot_product(store: NumpyVectorStore) -> None:
    results = store.search(vectors(A)[0], k=3)
    assert [doc_id for doc_id, _ in results] == ["a", "c", "b"]
    assert [score for _, score in results] == pytest.approx([1.0, 0.6, 0.0])


def test_scores_are_plain_floats(store: NumpyVectorStore) -> None:
    assert all(type(score) is float for _, score in store.search(vectors(A)[0], k=3))


def test_k_limits_results(store: NumpyVectorStore) -> None:
    assert [i for i, _ in store.search(vectors(B)[0], k=2)] == ["b", "c"]


def test_k_larger_than_the_store_returns_everything(store: NumpyVectorStore) -> None:
    assert len(store.search(vectors(A)[0], k=10)) == 3


def test_ties_keep_insertion_order() -> None:
    s = NumpyVectorStore()
    s.add(vectors(A, A, A), ["x", "y", "z"])
    assert [i for i, _ in s.search(vectors(A)[0], k=3)] == ["x", "y", "z"]


def test_add_twice_appends(store: NumpyVectorStore) -> None:
    store.add(vectors([0.8, 0.6]), ["d"])
    assert len(store) == 4
    assert [i for i, _ in store.search(vectors(A)[0], k=2)] == ["a", "d"]


def test_empty_store() -> None:
    s = NumpyVectorStore()
    assert len(s) == 0
    assert s.search(vectors(A)[0], k=5) == []


def test_k_below_one(store: NumpyVectorStore) -> None:
    with pytest.raises(QueryError):
        store.search(vectors(A)[0], k=0)


def test_vectors_must_be_a_matrix() -> None:
    with pytest.raises(ValueError, match="2-D"):
        NumpyVectorStore().add(np.array(A, dtype=np.float32), ["a"])


def test_one_id_per_vector() -> None:
    with pytest.raises(ValueError, match="ids"):
        NumpyVectorStore().add(vectors(A, B), ["a"])


def test_same_dimension_as_before(store: NumpyVectorStore) -> None:
    with pytest.raises(ValueError, match="dimension"):
        store.add(vectors([1.0, 0.0, 0.0]), ["d"])


@pytest.mark.parametrize("new_ids", [["d", "d"], ["a"]])
def test_ids_must_be_unique(store: NumpyVectorStore, new_ids: list[str]) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        store.add(vectors(*[A] * len(new_ids)), new_ids)


def test_save_and_load_round_trip(store: NumpyVectorStore, tmp_path: Path) -> None:
    store.save(tmp_path)
    assert (tmp_path / "vectors.npy").is_file() and (tmp_path / "ids.json").is_file()
    loaded = NumpyVectorStore.load(tmp_path)
    assert len(loaded) == 3
    assert loaded.search(vectors(C)[0], k=3) == store.search(vectors(C)[0], k=3)


def test_load_missing(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError):
        NumpyVectorStore.load(tmp_path)
