"""Tests for SentenceTransformerEmbedder, the wrapper around the real MiniLM model.

The fast tests replace the model with a stand-in, so nothing is downloaded. The one real-model
test is marked slow: run it with `uv run pytest -m slow` (it downloads about 90 MB once).
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from policy_qa.core.interfaces import Embedder
from policy_qa.retrieval import embeddings
from policy_qa.retrieval.embeddings import SentenceTransformerEmbedder


class StandInModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def encode(self, texts: Sequence[str], **options: Any) -> np.ndarray:
        self.calls.append(options)
        return np.ones((len(texts), 3), dtype=np.float64) / np.sqrt(3)


def test_is_an_embedder() -> None:
    assert isinstance(SentenceTransformerEmbedder("any/model"), Embedder)


def test_does_not_load_the_model_on_creation() -> None:
    SentenceTransformerEmbedder("no/such-model")  # no download, no error


def test_loads_once_and_returns_normalised_float32(monkeypatch: pytest.MonkeyPatch) -> None:
    model = StandInModel()
    loads: list[str] = []
    monkeypatch.setattr(embeddings, "_load_model", lambda name: loads.append(name) or model)
    embedder = SentenceTransformerEmbedder("some/model")
    first = embedder.embed(["a", "b"])
    embedder.embed(["c"])
    assert loads == ["some/model"]
    assert first.shape == (2, 3) and first.dtype == np.float32
    assert all(call.get("normalize_embeddings") is True for call in model.calls)


def test_no_texts_gives_an_empty_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embeddings, "_load_model", lambda name: StandInModel())
    assert SentenceTransformerEmbedder("m").embed([]).shape[0] == 0


@pytest.mark.slow
def test_real_model_unit_vectors_and_similarity() -> None:
    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    query, near, far = embedder.embed(
        ["money for schools", "education allocation", "road construction"]
    )
    assert np.allclose([np.linalg.norm(v) for v in (query, near, far)], 1, atol=1e-5)
    assert query @ near > query @ far
