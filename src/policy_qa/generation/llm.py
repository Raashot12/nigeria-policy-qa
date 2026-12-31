"""The real answer writer: Claude, through Anthropic's official Python SDK.

Sign in once with `ant auth login` (or set ANTHROPIC_API_KEY in your own terminal): the SDK finds
the credentials itself, so no key is ever stored in this project. Every failure becomes an
``LLMError`` with one line saying what to do, so the CLI never shows a traceback.
"""

from typing import Any

import anthropic

from policy_qa.core.exceptions import LLMError, UsageLimitError

# Models that support server-side refusal fallbacks: if the model declines, the API retries the
# same request on a suitable model inside the same call. Other models (Haiku) are called without.
FALLBACK_MODELS = {
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
SIGN_IN = "run `ant auth login` or set ANTHROPIC_API_KEY"
ANSWER_MAX_TOKENS = 4000  # room for the model's thinking as well as its short answer
# How Anthropic words a 400 error when a spending limit set in the Console, or the credit, runs out.
SPENT_MESSAGES = ("reached your specified", "credit balance is too low")
FINISHED = {"end_turn", "stop_sequence"}  # the only stop reasons that mean a complete reply


class ClaudeClient:
    """Asks a Claude model for a reply. Satisfies the ``LLMClient`` protocol.

    ``effort`` (low ... max) controls how hard the model thinks. Thinking itself is always on for
    current models, so no ``thinking`` setting is sent. ``client`` lets tests pass a stand-in.
    """

    def __init__(self, model: str, effort: str, client: Any | None = None) -> None:
        self.model = model
        self.effort = effort
        self._client = client  # created on the first call, so importing costs nothing

    def generate(self, prompt: str, *, max_tokens: int) -> str:
        """Return the model's text reply to ``prompt``. Raises ``LLMError`` on any failure."""
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": self.effort},
        }
        try:
            if self._client is None:
                self._client = anthropic.Anthropic()
            if self.model in FALLBACK_MODELS:
                response = self._client.beta.messages.create(
                    **request, betas=[FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = self._client.messages.create(**request)
        except (anthropic.AnthropicError, TypeError) as error:
            raise translate_api_error(error, self.model) from None
        check_stop_reason(response.stop_reason)
        return "".join(block.text for block in response.content if block.type == "text").strip()


def translate_api_error(error: Exception, model: str) -> LLMError:
    """The one-line ``LLMError`` for a failed call. An unrelated ``TypeError`` is raised again.

    Shared with the LangChain version, whose errors are subclasses of the SDK's.
    """
    if isinstance(error, TypeError):  # what the SDK raises when it found no credentials at all
        if "auth" not in str(error).lower() and "api_key" not in str(error).lower():
            raise error
        return LLMError(f"not signed in to the Claude API: {SIGN_IN}")
    if isinstance(error, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
        return LLMError(f"not signed in to the Claude API: {SIGN_IN}")
    if isinstance(error, anthropic.NotFoundError):
        return LLMError(f"unknown model {model!r}: check POLICY_QA_LLM_MODEL")
    if isinstance(error, anthropic.RateLimitError):
        return LLMError("rate limited by the Claude API: try again in a minute")
    if isinstance(error, anthropic.BadRequestError):
        message = str(error).lower()
        if any(words in message for words in SPENT_MESSAGES):
            return UsageLimitError("the monthly limit for the Claude API has been reached")
    if isinstance(error, anthropic.APIConnectionError):
        return LLMError("could not reach the Claude API: check the internet connection")
    return LLMError(f"Claude API error: {type(error).__name__}")


def check_stop_reason(stop_reason: str | None) -> None:
    """Raise ``LLMError`` unless the reply is finished: anything else may be cut off part-way."""
    if stop_reason == "refusal":
        raise LLMError("the model declined to answer this question")
    if stop_reason == "max_tokens":
        raise LLMError("the answer was cut off (max_tokens): try again")
    if stop_reason not in FINISHED:
        raise LLMError(f"the model did not finish its answer ({stop_reason}): try again")
