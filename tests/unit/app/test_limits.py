"""The question limits that spread the owner's monthly budget out (design section 6)."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import pytest

from policy_qa.app.limits import (
    DAILY_QUESTIONS,
    VISIT_QUESTIONS,
    CountedLLM,
    DailyLimit,
    LimitReachedError,
    VisitLimit,
)
from policy_qa.core.interfaces import LLMClient
from tests.fakes import FakeLLM


def clock(*moment: int) -> Callable[[], datetime]:
    return lambda: datetime(*moment, tzinfo=UTC)  # type: ignore[arg-type,misc]


def test_the_limits_the_owner_approved() -> None:
    assert (DAILY_QUESTIONS, VISIT_QUESTIONS) == (15, 3)


def test_last_question_of_the_day() -> None:
    day = DailyLimit(15, now=clock(2027, 1, 5, 12, 0))
    assert day.left() == 15
    assert [day.take() for _ in range(16)] == [True] * 15 + [False]
    assert day.left() == 0


def test_new_day_starts_at_midnight_in_lagos() -> None:
    """Lagos is one hour ahead of UTC, so its midnight is 23:00 UTC."""
    moment = datetime(2027, 1, 5, 22, 59, tzinfo=UTC)
    day = DailyLimit(1, now=lambda: moment)
    assert day.take()
    assert not day.take()
    moment = datetime(2027, 1, 5, 23, 0, tzinfo=UTC)
    assert day.left() == 1
    assert day.take()
    assert not day.take()


def test_two_visitors_one_question_left() -> None:
    day = DailyLimit(1, now=clock(2027, 1, 5, 12, 0))
    with ThreadPoolExecutor(20) as pool:
        taken = list(pool.map(lambda _: day.take(), range(200)))
    assert taken.count(True) == 1


def test_real_clock_is_the_default() -> None:
    assert DailyLimit(2).left() == 2


def test_counts_each_call_and_passes_it_on() -> None:
    llm, day, visit = FakeLLM("reply"), DailyLimit(15), VisitLimit(3)
    counted = CountedLLM(llm, day, visit)
    assert isinstance(counted, LLMClient)
    assert counted.generate("prompt", max_tokens=10) == "reply"
    assert llm.prompts == ["prompt"]
    assert (day.left(), visit.left()) == (14, 2)


def test_visit_limit() -> None:
    llm, day, visit = FakeLLM("reply"), DailyLimit(15), VisitLimit(3)
    counted = CountedLLM(llm, day, visit)
    for _ in range(3):
        counted.generate("prompt", max_tokens=10)
    with pytest.raises(LimitReachedError) as caught:
        counted.generate("prompt", max_tokens=10)
    assert caught.value.scope == "visit"
    assert len(llm.prompts) == 3
    assert day.left() == 12  # a refused question doesn't use up the day


def test_day_limit() -> None:
    llm, visit = FakeLLM("reply"), VisitLimit(3)
    with pytest.raises(LimitReachedError) as caught:
        CountedLLM(llm, DailyLimit(0), visit).generate("prompt", max_tokens=10)
    assert caught.value.scope == "day"
    assert llm.prompts == []
    assert visit.left() == 3  # nor does it use up the visit
