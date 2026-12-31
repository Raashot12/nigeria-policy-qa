"""Tests for ClaudeClient, with a stand-in SDK client: no network, no cost.

The one real call is the `live` test at the bottom (off by default: `uv run pytest -m live`).
"""

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from policy_qa.core.exceptions import LLMError, UsageLimitError
from policy_qa.core.interfaces import LLMClient
from policy_qa.generation.llm import ClaudeClient


def reply(*blocks: tuple[str, str], stop_reason: str = "end_turn") -> SimpleNamespace:
    content = [SimpleNamespace(type=kind, text=text, thinking=text) for kind, text in blocks]
    return SimpleNamespace(content=content, stop_reason=stop_reason)


class StandIn:
    """Looks like anthropic.Anthropic(): records each create() call and returns a set reply."""

    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._response = response or reply(("text", "Answer [1]."))
        self._error = error
        self.messages = SimpleNamespace(create=self._recorder("plain"))
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._recorder("beta")))

    def _recorder(self, endpoint: str):  # type: ignore[no-untyped-def]
        def create(**kwargs: Any) -> Any:
            self.calls.append((endpoint, kwargs))
            if self._error is not None:
                raise self._error
            return self._response

        return create


def test_is_an_llm_client() -> None:
    assert isinstance(ClaudeClient("claude-opus-5-5", "medium"), LLMClient)


def test_creates_no_client_until_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(anthropic, "Anthropic", lambda: pytest.fail("created too early"))
    ClaudeClient("claude-opus-5-5", "medium")


def test_opus_sends_fallbacks_on_the_beta_endpoint() -> None:
    sdk = StandIn()
    ClaudeClient("claude-opus-5-5", "medium", client=sdk).generate("prompt", max_tokens=4000)
    ((endpoint, kwargs),) = sdk.calls
    assert endpoint == "beta"
    assert kwargs["betas"] == ["server-side-fallback-2026-07-01"]
    assert kwargs["fallbacks"] == "default"


def test_haiku_uses_the_plain_endpoint_without_fallbacks() -> None:
    sdk = StandIn()
    ClaudeClient("claude-haiku-5-5", "low", client=sdk).generate("prompt", max_tokens=500)
    ((endpoint, kwargs),) = sdk.calls
    assert endpoint == "plain"
    assert "fallbacks" not in kwargs and "betas" not in kwargs


def test_sends_model_prompt_effort_and_max_tokens_without_thinking() -> None:
    sdk = StandIn()
    ClaudeClient("claude-opus-5-5", "high", client=sdk).generate("the prompt", max_tokens=4000)
    kwargs = sdk.calls[0][1]
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["max_tokens"] == 4000
    assert kwargs["messages"] == [{"role": "user", "content": "the prompt"}]
    assert kwargs["output_config"] == {"effort": "high"}
    assert "thinking" not in kwargs


def test_joins_text_blocks_and_skips_thinking() -> None:
    sdk = StandIn(reply(("thinking", "secret"), ("text", "Part one [1]. "), ("text", "Two [2].")))
    text = ClaudeClient("claude-opus-5-5", "medium", client=sdk).generate("p", max_tokens=10)
    assert text == "Part one [1]. Two [2]."


@pytest.mark.parametrize(
    ("stop_reason", "message"),
    [("refusal", "declined to answer"), ("max_tokens", "cut off")],
)
def test_refusal_and_cut_off_raise(stop_reason: str, message: str) -> None:
    sdk = StandIn(reply(("text", "partial"), stop_reason=stop_reason))
    with pytest.raises(LLMError, match=message):
        ClaudeClient("claude-opus-5-5", "medium", client=sdk).generate("p", max_tokens=10)


REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(cls: type[anthropic.APIStatusError], code: int) -> anthropic.APIStatusError:
    return cls("error", response=httpx2.Response(code, request=REQUEST), body=None)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            status_error(anthropic.AuthenticationError, 401),
            "run `ant auth login` or set ANTHROPIC_API_KEY",
        ),
        (
            status_error(anthropic.PermissionDeniedError, 403),
            "run `ant auth login` or set ANTHROPIC_API_KEY",
        ),
        (status_error(anthropic.NotFoundError, 404), "unknown model 'claude-opus-5-5'"),
        (status_error(anthropic.RateLimitError, 429), "rate limited"),
        (anthropic.APIConnectionError(request=REQUEST), "could not reach the Claude API"),
        (status_error(anthropic.InternalServerError, 500), "Claude API error: InternalServerError"),
    ],
)
def test_sdk_errors_become_one_line_llm_errors(error: Exception, message: str) -> None:
    """Review Focus 3."""
    sdk = StandIn(error=error)
    with pytest.raises(LLMError, match=message):
        ClaudeClient("claude-opus-5-5", "medium", client=sdk).generate("p", max_tokens=10)


@pytest.mark.live
def test_live_haiku_answers_from_a_source() -> None:
    """Costs a small fraction of a cent. Run with: uv run pytest -m live"""
    prompt = (
        "Answer from the source only, citing it as [1].\n\n"
        "[1] 2026 Budget Speech, web page\nDefence and security: 5.41 trillion naira.\n\n"
        "Question: How much is allocated to defence and security?"
    )
    text = ClaudeClient("claude-haiku-5-5", "low").generate(prompt, max_tokens=1000)
    assert "[1]" in text and "5.41" in text


def test_no_credentials_at_all_is_a_sign_in_error() -> None:
    """What SDK 2.x raises when it finds neither a key nor an `ant auth login` profile."""
    error = TypeError(
        "Could not resolve authentication method. Expected one of api_key, auth_token, or "
        "credentials to be set."
    )
    sdk = StandIn(error=error)
    with pytest.raises(LLMError, match="run `ant auth login` or set ANTHROPIC_API_KEY"):
        ClaudeClient("claude-opus-5-5", "medium", client=sdk).generate("p", max_tokens=10)


def test_other_type_errors_are_not_hidden() -> None:
    sdk = StandIn(error=TypeError("unexpected keyword argument 'x'"))
    with pytest.raises(TypeError):
        ClaudeClient("claude-opus-5-5", "medium", client=sdk).generate("p", max_tokens=10)


@pytest.mark.parametrize(
    "stop_reason",
    [
        "pause_turn",
        "server_timeout",
        "model_context_window_exceeded",
        "compaction",
        "something_new",
    ],
)
def test_any_incomplete_reply_is_an_error_not_an_answer(stop_reason: str) -> None:
    """Final review: a cut-off reply that already holds a valid [1] must never become an answer."""
    sdk = StandIn(reply(("text", "Partial answer [1]"), stop_reason=stop_reason))
    with pytest.raises(LLMError, match=f"did not finish its answer \\({stop_reason}\\)"):
        ClaudeClient("claude-opus-5-5", "medium", client=sdk).generate("p", max_tokens=10)


def test_stop_sequence_is_a_finished_reply() -> None:
    sdk = StandIn(reply(("text", "Done [1]."), stop_reason="stop_sequence"))
    assert (
        ClaudeClient("claude-opus-5-5", "medium", client=sdk).generate("p", max_tokens=10)
        == "Done [1]."
    )


def bad_request(message: str) -> anthropic.BadRequestError:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.BadRequestError(
        message, response=httpx2.Response(400, request=request), body=None
    )


@pytest.mark.parametrize(
    "message",
    [
        "You have reached your specified workspace API usage limits. You will regain access on "
        "2027-02-01 at 00:00 UTC.",
        "You have reached your specified API usage limits.",
        "You have reached your specified monthly usage limits.",
        "Your credit balance is too low to access the Anthropic API.",
    ],
)
def test_monthly_limit_error(message: str) -> None:
    """The app's spending stop: the page says so, and its free parts keep working."""
    client = ClaudeClient("claude-opus-5-5", "medium", client=StandIn(error=bad_request(message)))
    with pytest.raises(UsageLimitError) as caught:
        client.generate("prompt", max_tokens=4000)
    assert str(caught.value) == "the monthly limit for the Claude API has been reached"


def test_other_bad_request_is_not_a_limit() -> None:
    error = bad_request("max_tokens: must be greater than 0")
    client = ClaudeClient("claude-opus-5-5", "medium", client=StandIn(error=error))
    with pytest.raises(LLMError, match="Claude API error: BadRequestError") as caught:
        client.generate("prompt", max_tokens=4000)
    assert not isinstance(caught.value, UsageLimitError)
