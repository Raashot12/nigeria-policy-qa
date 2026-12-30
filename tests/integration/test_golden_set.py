"""The real golden question set must load and meet the rules in design section 8."""

from collections import Counter
from pathlib import Path

import pytest

from policy_qa.evaluation.dataset import GoldenQuestion, load_golden
from policy_qa.ingest.corpus import load_sources

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def questions() -> list[GoldenQuestion]:
    sources = load_sources(ROOT / "data" / "corpus" / "sources.csv")
    return load_golden(ROOT / "data" / "eval" / "golden_qa.jsonl", sources)


def test_at_least_30_questions(questions: list[GoldenQuestion]) -> None:
    assert len(questions) >= 30


def test_every_document_has_at_least_3(questions: list[GoldenQuestion]) -> None:
    sources = load_sources(ROOT / "data" / "corpus" / "sources.csv")
    per_document = Counter(q.doc_id for q in questions)
    assert {entry.doc_id: per_document[entry.doc_id] >= 3 for entry in sources} == {
        entry.doc_id: True for entry in sources
    }


def test_about_a_third_are_kept_back(questions: list[GoldenQuestion]) -> None:
    share = sum(q.split == "test" for q in questions) / len(questions)
    assert 0.30 <= share <= 0.40


def test_every_page_holding_the_evidence_is_accepted(questions: list[GoldenQuestion]) -> None:
    """If a document repeats a fact on another page, finding that page must count as right.

    Needs the real documents (not in git): skipped when they haven't been downloaded.
    """
    import re

    from policy_qa.ingest.html_loader import HtmlLoader
    from policy_qa.ingest.pdf_loader import PdfLoader
    from policy_qa.text.cleaning import clean_pages

    raw = ROOT / "data" / "raw" / "corpus"
    sources = {e.doc_id: e for e in load_sources(ROOT / "data" / "corpus" / "sources.csv")}
    if not all((raw / e.filename).is_file() for e in sources.values()):
        pytest.skip("the library documents aren't downloaded (scripts/fetch_corpus.py)")

    pages: dict[str, list[str]] = {}
    for doc_id, entry in sources.items():
        loader = PdfLoader() if entry.format == "pdf" else HtmlLoader()
        doc = clean_pages(loader.load(raw / entry.filename))
        pages[doc_id] = [re.sub(r"\s+", " ", page.text) for page in doc.pages]

    unlisted = {
        q.id: [n for n, text in enumerate(pages[q.doc_id], 1) if q.evidence in text]
        for q in questions
    }
    assert {
        q.id: unlisted[q.id] for q in questions if not set(unlisted[q.id]) <= set(q.pages)
    } == {}
    assert all(unlisted[q.id] for q in questions), "every evidence quote must be on a page"


# --- part 2: expected answers and unanswerable questions ---------------------------------------


def _normal(text: str) -> str:
    return " ".join(text.lower().replace(",", "").replace("\u20a6", "n").split())


def test_every_golden_question_has_an_answer(questions: list[GoldenQuestion]) -> None:
    assert [q.id for q in questions if not q.answer.strip()] == []


def test_every_answer_is_on_its_page(questions: list[GoldenQuestion]) -> None:
    """At least one wording of each expected answer is on an expected page.

    Needs the real documents (not in git): skipped when they haven't been downloaded.
    """
    import re

    from policy_qa.ingest.html_loader import HtmlLoader
    from policy_qa.ingest.pdf_loader import PdfLoader
    from policy_qa.text.cleaning import clean_pages

    raw = ROOT / "data" / "raw" / "corpus"
    sources = {e.doc_id: e for e in load_sources(ROOT / "data" / "corpus" / "sources.csv")}
    if not all((raw / e.filename).is_file() for e in sources.values()):
        pytest.skip("the library documents aren't downloaded (scripts/fetch_corpus.py)")
    pages: dict[str, list[str]] = {}
    for doc_id, entry in sources.items():
        loader = PdfLoader() if entry.format == "pdf" else HtmlLoader()
        pages[doc_id] = [
            _normal(re.sub(r"\s+", " ", p.text))
            for p in clean_pages(loader.load(raw / entry.filename)).pages
        ]
    missing = [
        q.id
        for q in questions
        if not any(
            _normal(wording) in pages[q.doc_id][page - 1]
            for wording in q.answer.split("|")
            for page in q.pages
        )
    ]
    assert missing == []


def test_not_found_set_has_about_8_with_a_third_test() -> None:
    from policy_qa.evaluation.dataset import load_not_found

    questions = load_not_found(ROOT / "data" / "eval" / "not_found.jsonl")
    assert 7 <= len(questions) <= 10
    assert 0.25 <= sum(q.split == "test" for q in questions) / len(questions) <= 0.40
