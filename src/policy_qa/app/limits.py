"""How many new questions visitors may ask: a few per visit, and a fixed number a day for everyone.

These limits spread the owner's monthly budget out. The hard stop is the spending limit set at
Anthropic: these counts live in memory, so they start again whenever the app restarts.
"""

import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Literal

from policy_qa.core.exceptions import PolicyQAError
from policy_qa.core.interfaces import LLMClient

DAILY_QUESTIONS = 15  # for all visitors together: about US$18 a month at 4 cents a question
VISIT_QUESTIONS = 3
LAGOS = timezone(timedelta(hours=1))  # Nigeria has no daylight saving time


class LimitReachedError(PolicyQAError):
    """No new questions are left: for this ``visit``, or for everyone until tomorrow (``day``)."""

    def __init__(self, scope: Literal["day", "visit"]) -> None:
        super().__init__(f"no new questions left this {scope}")
        self.scope = scope


def _now() -> datetime:
    return datetime.now(LAGOS)


class DailyLimit:
    """A count shared by all visitors that starts again at midnight in Lagos.

    Visitors' pages run in separate threads, so checking the count and taking from it happen
    under one lock: two visitors can never both take the last question.
    """

    def __init__(self, limit: int, now: Callable[[], datetime] = _now) -> None:
        self._limit = limit
        self._now = now
        self._lock = threading.Lock()
        self._day = now().astimezone(LAGOS).date()
        self._used = 0

    def take(self) -> bool:
        """Use one question. False (and nothing used) when none are left today."""
        with self._lock:
            self._start_new_day()
            if self._used >= self._limit:
                return False
            self._used += 1
            return True

    def left(self) -> int:
        """How many questions are left today."""
        with self._lock:
            self._start_new_day()
            return self._limit - self._used

    def _start_new_day(self) -> None:
        today = self._now().astimezone(LAGOS).date()
        if today != self._day:
            self._day, self._used = today, 0


class VisitLimit:
    """One visitor's own count. Each visit has its own, so it needs no lock and never resets."""

    def __init__(self, limit: int) -> None:
        self._left = limit

    def take(self) -> bool:
        """Use one question. False when this visit has none left."""
        if self._left <= 0:
            return False
        self._left -= 1
        return True

    def left(self) -> int:
        """How many questions this visit has left."""
        return self._left


class CountedLLM:
    """A language model that counts every call first. Satisfies the ``LLMClient`` protocol.

    Counting here, and not in the page, means no path through the app can reach the paid model
    uncounted, and a question that needs no call is never counted.
    """

    def __init__(self, llm: LLMClient, day: DailyLimit, visit: VisitLimit) -> None:
        self._llm = llm
        self._day = day
        self._visit = visit

    def generate(self, prompt: str, *, max_tokens: int) -> str:
        """Count the question, then ask the model. ``LimitReachedError`` means it wasn't asked."""
        if self._visit.left() <= 0:
            raise LimitReachedError("visit")
        if not self._day.take():
            raise LimitReachedError("day")
        self._visit.take()
        return self._llm.generate(prompt, max_tokens=max_tokens)
