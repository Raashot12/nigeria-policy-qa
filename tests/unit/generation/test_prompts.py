"""Tests for build_prompt: the rules, the numbered sources, then the question."""

from policy_qa.core.models import Chunk, SearchHit
from policy_qa.generation.prompts import NOT_FOUND, build_prompt

TITLES = {"mtef": "2026-2028 MTEF and FSP", "speech": "2026 Budget Speech"}
FORMATS = {"mtef": "pdf", "speech": "html"}
OIL = "A benchmark crude oil price of US$64.90 per barrel has been proposed for 2026."
SECURITY = "Defence and security: 5.41 trillion naira."


def hit(doc_id: str, page: int, text: str) -> SearchHit:
    return SearchHit(Chunk(f"{doc_id}:p{page}:c0", doc_id, text, 0, len(text), page), 0.7, "")


HITS = [hit("mtef", 32, OIL), hit("speech", 1, SECURITY)]
QUESTION = "What oil price is the 2026 budget based on?"


def prompt() -> str:
    return build_prompt(QUESTION, HITS, TITLES, FORMATS)


def test_sources_are_numbered_in_hit_order_with_title_and_page() -> None:
    text = prompt()
    assert "[1] 2026-2028 MTEF and FSP, page 32" in text
    assert text.index("[1] 2026-2028 MTEF") < text.index("[2] 2026 Budget Speech")


def test_web_page_sources_say_web_page() -> None:
    assert "[2] 2026 Budget Speech, web page" in prompt()
    assert "page 1" not in prompt()


def test_passage_text_is_included_verbatim() -> None:
    assert OIL in prompt() and SECURITY in prompt()


def test_question_comes_last() -> None:
    text = prompt()
    assert text.rstrip().endswith(QUESTION)
    assert text.index(SECURITY) < text.rindex(QUESTION)


def test_rules_name_the_not_found_sentence_exactly() -> None:
    assert NOT_FOUND == "Not found in the provided documents."
    assert NOT_FOUND in prompt()


def test_rules_include_the_year_rule_and_citation_format() -> None:
    text = prompt()
    assert "names a year" in text
    assert "[n]" in text


def test_rules_come_before_the_sources() -> None:
    text = prompt()
    assert text.index(NOT_FOUND) < text.index("[1] 2026-2028 MTEF")


def test_no_hits_still_builds() -> None:
    assert build_prompt(QUESTION, [], TITLES, FORMATS).rstrip().endswith(QUESTION)


def test_rules_ask_for_plain_text() -> None:
    """The answer is printed in a terminal: Markdown like **bold** would show as asterisks."""
    assert "plain text" in prompt() and "Markdown" in prompt()
