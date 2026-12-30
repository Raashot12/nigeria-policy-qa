"""Check the model's reply: find its [n] citations and make sure each one points to a passage
that was actually sent. An answer whose citations don't check out is never treated as sound.
"""

import re
from collections.abc import Sequence

from policy_qa.core.models import Answer, Citation, SearchHit
from policy_qa.generation.prompts import NOT_FOUND

# "[1]", "[12]" or a group "[1, 3]". Only one or two digits, so a year like "[2025]" is not a
# citation (design: Review Focus 1).
MARKER = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")


def cited_numbers(text: str) -> list[int]:
    """Every number cited in ``text``, in order, including repeats and out-of-range ones."""
    return [int(n) for group in MARKER.findall(text) for n in group.split(",")]


def parse_citations(text: str, hits: Sequence[SearchHit]) -> list[Citation]:
    """The citations in ``text`` that point to a hit (1..len(hits)), at their first appearance."""
    citations: list[Citation] = []
    seen: set[int] = set()
    for number in cited_numbers(text):
        if 1 <= number <= len(hits) and number not in seen:
            seen.add(number)
            chunk = hits[number - 1].chunk
            citations.append(Citation(number, chunk.doc_id, chunk.page, chunk.text))
    return citations


def check_answer(question: str, text: str, hits: Sequence[SearchHit]) -> Answer:
    """Turn the model's reply into an ``Answer`` with a status.

    - ``not_found``: the reply starts with the not-found sentence (any case, with or without its
      full stop), even if the model added more after it.
    - ``unverified``: the reply cites nothing, or cites a number that wasn't a source.
    - ``answered``: otherwise; ``citations`` lists the sources it cites.
    """
    reply = text.strip()
    if reply.lower().startswith(NOT_FOUND.rstrip(".").lower()):
        return Answer(question, NOT_FOUND, (), tuple(hits), "not_found")

    numbers = cited_numbers(reply)
    if not numbers or any(not 1 <= n <= len(hits) for n in numbers):
        return Answer(question, reply, (), tuple(hits), "unverified")
    return Answer(question, reply, tuple(parse_citations(reply, hits)), tuple(hits), "answered")
