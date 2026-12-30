"""Check the model's reply: find its [n] citations and make sure each one points to a passage
that was actually sent. An answer whose citations don't check out is never treated as sound.
"""

import re
from collections.abc import Mapping, Sequence

from policy_qa.core.models import Answer, Citation, SearchHit
from policy_qa.generation.prompts import NOT_FOUND

# "[1]", "[12]" or a group "[1, 3]". Only one or two digits, so a year like "[2025]" is not a
# citation (design: Review Focus 1).
MARKER = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
# A figure: digits with optional thousands commas and decimals ("1,514.38", "75.00", "27" of
# "27th"). It may follow a letter or sign ("N13.12", "US$75") but not another digit or a point.
FIGURE = re.compile(r"(?<![\d.])\d[\d,]*(?:\.\d+)?")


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


def figures(text: str) -> set[float]:
    """The numbers written in ``text`` (citation markers excluded), as values: "1,514.38",
    "1514.38" and "N1,514.38" are all 1514.38; "US$75.00" and "75" are both 75."""
    values = set()
    for match in FIGURE.findall(MARKER.sub(" ", text)):
        digits = match.replace(",", "")
        if digits:
            values.add(float(digits))
    return values


def check_answer(
    question: str,
    text: str,
    hits: Sequence[SearchHit],
    *,
    titles: Mapping[str, str] | None = None,
) -> Answer:
    """Turn the model's reply into an ``Answer`` with a status.

    - ``not_found``: the reply starts with the not-found sentence (any case, with or without its
      full stop), even if the model added more after it.
    - ``unverified``: the reply cites nothing, cites a number that wasn't a source, or contains a
      figure that isn't in any passage it cites (nor in a cited document's title, nor in the
      question). A figure the model worked out itself is unverified too: the rules say to copy
      figures exactly.
    - ``answered``: otherwise; ``citations`` lists the sources it cites.
    """
    reply = text.strip()
    if reply.lower().startswith(NOT_FOUND.rstrip(".").lower()):
        return Answer(question, NOT_FOUND, (), tuple(hits), "not_found")

    numbers = cited_numbers(reply)
    if not numbers or any(not 1 <= n <= len(hits) for n in numbers):
        return Answer(question, reply, (), tuple(hits), "unverified")
    citations = tuple(parse_citations(reply, hits))
    titles = titles or {}
    allowed = figures(question)
    for citation in citations:
        allowed |= figures(citation.quote) | figures(titles.get(citation.doc_id, ""))
    if not figures(reply) <= allowed:
        return Answer(question, reply, (), tuple(hits), "unverified")
    return Answer(question, reply, citations, tuple(hits), "answered")
