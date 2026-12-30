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


# --- FakeLLM (Stage 3 part 2) -------------------------------------------------------------------


def test_fake_llm_is_an_llm_client() -> None:
    from policy_qa.core.interfaces import LLMClient
    from tests.fakes import FakeLLM

    assert isinstance(FakeLLM(), LLMClient)


def test_fake_llm_records_prompts_and_replies() -> None:
    from tests.fakes import FakeLLM

    fixed = FakeLLM("An answer [1].")
    assert fixed.generate("first prompt", max_tokens=100) == "An answer [1]."
    echo = FakeLLM(lambda prompt: prompt.upper())
    assert echo.generate("abc", max_tokens=10) == "ABC"
    assert (fixed.prompts, echo.prompts) == (["first prompt"], ["abc"])


def test_fake_llm_can_raise() -> None:
    import pytest

    from policy_qa.core.exceptions import LLMError, PolicyQAError
    from tests.fakes import FakeLLM

    assert issubclass(LLMError, PolicyQAError)
    with pytest.raises(LLMError, match="offline"):
        FakeLLM(error=LLMError("offline")).generate("x", max_tokens=10)
