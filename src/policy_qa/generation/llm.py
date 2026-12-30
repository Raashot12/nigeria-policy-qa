"""The real answer writer: Claude, through Anthropic's official Python SDK.

Sign in once with `ant auth login` (or set ANTHROPIC_API_KEY in your own terminal): the SDK finds
the credentials itself, so no key is ever stored in this project. Every failure becomes an
``LLMError`` with one line saying what to do, so the CLI never shows a traceback.
"""

from typing import Any

import anthropic

from policy_qa.core.exceptions import LLMError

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
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
            raise LLMError(f"not signed in to the Claude API: {SIGN_IN}") from None
        except anthropic.NotFoundError:
            raise LLMError(f"unknown model {self.model!r}: check POLICY_QA_LLM_MODEL") from None
        except anthropic.RateLimitError:
            raise LLMError("rate limited by the Claude API: try again in a minute") from None
        except anthropic.APIConnectionError:
            raise LLMError(
                "could not reach the Claude API: check the internet connection"
            ) from None
        except anthropic.AnthropicError as error:
            raise LLMError(f"Claude API error: {type(error).__name__}") from None
        except TypeError as error:  # the SDK found no credentials at all
            if "auth" in str(error).lower() or "api_key" in str(error).lower():
                raise LLMError(f"not signed in to the Claude API: {SIGN_IN}") from None
            raise

        # Only a finished reply can be an answer: anything else may be cut off part-way.
        if response.stop_reason == "refusal":
            raise LLMError("the model declined to answer this question")
        if response.stop_reason == "max_tokens":
            raise LLMError("the answer was cut off (max_tokens): try again")
        if response.stop_reason not in FINISHED:
            raise LLMError(
                f"the model did not finish its answer ({response.stop_reason}): try again"
            )
        return "".join(block.text for block in response.content if block.type == "text").strip()
