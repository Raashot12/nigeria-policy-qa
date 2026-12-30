"""A stand-in LangChain chat model. Only tests that need the optional extra may import this file."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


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
