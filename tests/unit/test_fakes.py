"""The test-only FakeEmbedder must behave like a real embedder in the ways tests rely on."""

import numpy as np

from policy_qa.core.interfaces import Embedder
from tests.fakes import FakeEmbedder


def test_fake_embedder_is_an_embedder() -> None:
    assert isinstance(FakeEmbedder(), Embedder)


def test_fake_embedder_rows_are_unit_length() -> None:
    vectors = FakeEmbedder().embed(["money for schools", "road bridges"])
    assert vectors.shape == (2, 64)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)


def test_fake_embedder_shared_words_score_higher() -> None:
    query, near, far = FakeEmbedder().embed(["schools money", "money for schools", "road bridges"])
    assert query @ near > query @ far


def test_fake_embedder_is_deterministic() -> None:
    assert np.array_equal(FakeEmbedder().embed(["schools"]), FakeEmbedder().embed(["schools"]))


def test_fake_embedder_text_without_words_is_a_zero_row() -> None:
    assert not FakeEmbedder().embed(["???"]).any()
