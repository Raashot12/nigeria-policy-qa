"""Tests for the LangChain answer chain, with a stand-in chat model: no network, no cost."""

import json
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest

pytest.importorskip("langchain_core")

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.vectorstores import InMemoryVectorStore

from policy_qa.config import Settings
from policy_qa.core.exceptions import LLMError
from policy_qa.core.models import Chunk, SearchHit
from policy_qa.generation.prompts import NOT_FOUND, build_prompt, format_sources
from policy_qa.integrations.langchain import chain, index
from policy_qa.integrations.langchain.retriever import LangChainRetriever
from tests.fakes import FakeLangChainEmbeddings

TEXTS = {1: "Schools get 5 billion naira.", 3: "Hospitals get 7 billion naira {in total}."}
CHUNKS = [Chunk(f"d:p{p}:lc0", "d", text, 0, len(text), p) for p, text in TEXTS.items()]


class FakeChat(BaseChatModel):
    """Gives one set reply, or raises one set error, and remembers every prompt it got."""

    reply: Any = "Schools get 5 billion naira [1]."
    stop_reason: str | None = "end_turn"
    error: Any = None
    prompts: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.prompts.append(messages[0].text)
        if self.error is not None:
            raise self.error
        message = AIMessage(self.reply, response_metadata={"stop_reason": self.stop_reason})
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Settings whose LangChain index is the two passages above."""
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "sources.csv").write_text(
        "doc_id,title,year,publisher,format,url,sha256,pages,fetched\n"
        f"d,The Budget,2026,Budget Office,pdf,https://example.gov.ng/d.pdf,{'a' * 64},3,"
        "2026-12-29\n",
        encoding="utf-8",
    )
    store = LangChainRetriever(InMemoryVectorStore(FakeLangChainEmbeddings()))
    store.index(CHUNKS)
    monkeypatch.setattr(index, "make_embeddings", lambda _: FakeLangChainEmbeddings())
    monkeypatch.setattr(index, "load_langchain_index", lambda *_: store.store)
    return Settings(data_dir=tmp_path, answer_min_similarity=0.1, _env_file=None)


def test_prompt_matches_handmade_rules_and_labels() -> None:
    """Both versions send Claude the same words, so the prompt can't explain a difference."""
    hits = [SearchHit(chunk, 1.0, "") for chunk in CHUNKS]
    titles, formats = {"d": "The Budget"}, {"d": "pdf"}
    model = FakeChat()
    chain.build_chain(model).invoke(
        {"question": "What do {schools} get?", "sources": format_sources(hits, titles, formats)}
    )
    assert model.prompts == [build_prompt("What do {schools} get?", hits, titles, formats)]


def test_answered_goes_through_our_checks(settings: Settings) -> None:
    answer = chain.ask_langchain("schools naira", settings, chat_model=FakeChat())
    assert answer.status == "answered"
    assert [c.page for c in answer.citations] == [1]
    assert len(answer.hits) == 2


def test_unsupported_figure_is_unverified(settings: Settings) -> None:
    model = FakeChat(reply="Schools get 99 billion naira [1].")
    assert chain.ask_langchain("schools naira", settings, chat_model=model).status == "unverified"


def test_thinking_blocks_are_left_out(settings: Settings) -> None:
    blocks = [
        {"type": "thinking", "thinking": "hmm", "signature": "s"},
        {"type": "text", "text": " Schools get 5 billion naira [1].\n"},
    ]
    answer = chain.ask_langchain("schools naira", settings, chat_model=FakeChat(reply=blocks))
    assert answer.text == "Schools get 5 billion naira [1]."


def test_below_threshold_is_not_found_without_a_call(settings: Settings) -> None:
    model = FakeChat()
    strict = settings.model_copy(update={"answer_min_similarity": 0.99})
    answer = chain.ask_langchain("schools naira", strict, chat_model=model)
    assert (answer.status, answer.text, len(answer.hits)) == ("not_found", NOT_FOUND, 1)
    assert model.prompts == []


@pytest.mark.parametrize(
    ("stop_reason", "message"),
    [("max_tokens", "cut off"), ("refusal", "declined"), ("pause_turn", "did not finish")],
)
def test_cut_off_and_refusal_raise_llm_error(
    settings: Settings, stop_reason: str, message: str
) -> None:
    with pytest.raises(LLMError, match=message):
        chain.ask_langchain("schools naira", settings, chat_model=FakeChat(stop_reason=stop_reason))


REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize(
    "error",
    [
        TypeError("Could not resolve authentication method. Expected one of api_key, ..."),
        anthropic.AuthenticationError(
            "error", response=httpx2.Response(401, request=REQUEST), body=None
        ),
    ],
)
def test_sign_in_error_is_one_line(settings: Settings, error: Exception) -> None:
    """Review Focus 4."""
    with pytest.raises(LLMError, match="run `ant auth login`") as caught:
        chain.ask_langchain("schools naira", settings, chat_model=FakeChat(error=error))
    assert "\n" not in str(caught.value)


class StandInAPI:
    """The real ChatAnthropic and SDK, talking to a local function instead of the network."""

    def __init__(self, settings: Settings, stop_reason: str = "end_turn") -> None:
        self.requests: list[httpx2.Request] = []
        self.stop_reason = stop_reason
        http = httpx2.Client(transport=httpx2.MockTransport(self._reply))
        self.model = chain.make_chat_model(settings)
        # Where ChatAnthropic keeps the SDK client it would otherwise create.
        self.model.__dict__["_client"] = anthropic.Anthropic(api_key="test", http_client=http)

    def _reply(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        body = {
            "id": "m",
            "type": "message",
            "role": "assistant",
            "model": "claude",
            "content": [{"type": "text", "text": "Schools get 5 billion naira [1]."}],
            "stop_reason": self.stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return httpx2.Response(200, json=body)


def test_real_chat_model_sends_our_settings(settings: Settings) -> None:
    api = StandInAPI(settings)
    answer = chain.ask_langchain("schools naira", settings, chat_model=api.model)
    assert answer.status == "answered"
    [request] = api.requests
    body = json.loads(request.content)
    assert request.headers["anthropic-beta"] == "server-side-fallback-2026-07-01"
    assert body.pop("messages")[0]["role"] == "user"
    assert body == {
        "model": "claude-opus-5-5",
        "max_tokens": 4000,
        "output_config": {"effort": "medium"},
        "fallbacks": "default",
    }


def test_haiku_is_sent_without_fallbacks(settings: Settings) -> None:
    haiku = settings.model_copy(update={"llm_model": "claude-haiku-5-5"})
    api = StandInAPI(haiku)
    chain.ask_langchain("schools naira", haiku, chat_model=api.model)
    [request] = api.requests
    assert "anthropic-beta" not in request.headers
    assert "fallbacks" not in json.loads(request.content)


def test_real_chat_model_reports_a_cut_off_reply(settings: Settings) -> None:
    """The stop reason must survive the trip through ChatAnthropic."""
    api = StandInAPI(settings, stop_reason="max_tokens")
    with pytest.raises(LLMError, match="cut off"):
        chain.ask_langchain("schools naira", settings, chat_model=api.model)
