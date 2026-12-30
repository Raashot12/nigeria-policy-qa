"""Tests for the Protocol interfaces in policy_qa.core.interfaces."""

from pathlib import Path

from policy_qa.core.interfaces import Loader, Retriever


def test_any_class_with_the_right_methods_is_a_retriever() -> None:
    class Dummy:
        def index(self, chunks: object) -> None: ...

        def search(self, query: str, k: int = 5) -> list[object]:
            return []

    assert isinstance(Dummy(), Retriever)
    assert not isinstance(object(), Retriever)


def test_any_class_with_a_load_method_is_a_loader() -> None:
    class Dummy:
        def load(self, path: Path) -> object: ...

    assert isinstance(Dummy(), Loader)
    assert not isinstance(object(), Loader)


def test_any_class_with_an_embed_method_is_an_embedder() -> None:
    from policy_qa.core.interfaces import Embedder

    class Dummy:
        def embed(self, texts: object) -> object: ...

    assert isinstance(Dummy(), Embedder)
    assert not isinstance(object(), Embedder)


def test_any_class_with_a_generate_method_is_an_llm_client() -> None:
    from policy_qa.core.interfaces import LLMClient

    class Dummy:
        def generate(self, prompt: str, *, max_tokens: int) -> str:
            return ""

    assert isinstance(Dummy(), LLMClient)
    assert not isinstance(object(), LLMClient)
