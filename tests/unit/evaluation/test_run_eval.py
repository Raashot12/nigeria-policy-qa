"""Tests for run_eval: scoring one retriever on a list of golden questions."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from policy_qa.core.exceptions import QueryError
from policy_qa.core.models import Chunk, SearchHit
from policy_qa.evaluation.dataset import GoldenQuestion, load_golden
from policy_qa.evaluation.run_eval import run_eval
from policy_qa.ingest.corpus import load_sources
from policy_qa.ingest.html_loader import HtmlLoader
from policy_qa.ingest.pdf_loader import PdfLoader
from policy_qa.retrieval.semantic import SemanticRetriever
from policy_qa.text.chunking import chunk_document
from policy_qa.text.cleaning import clean_pages
from tests.fakes import FakeEmbedder


@pytest.fixture
def questions(fixture_corpus_dir: Path, golden_sample_path: Path) -> list[GoldenQuestion]:
    return load_golden(golden_sample_path, load_sources(fixture_corpus_dir / "sources.csv"))


class AnswerKey:
    """A retriever that always puts the right page first: it must score 1.0 on everything."""

    def __init__(self, questions: Sequence[GoldenQuestion]) -> None:
        self._answers = {q.question: q for q in questions}

    def index(self, chunks: Sequence[Chunk]) -> None: ...

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        q = self._answers[query]
        chunk = Chunk(f"{q.doc_id}:p{q.pages[0]}:c0", q.doc_id, "x", 0, 1, q.pages[0])
        return [SearchHit(chunk, 1.0, "")]


class FindsNothing:
    def index(self, chunks: Sequence[Chunk]) -> None: ...

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        return []


def test_a_perfect_retriever_scores_one(questions: list[GoldenQuestion]) -> None:
    report = run_eval(AnswerKey(questions), questions, name="perfect")
    assert (report.name, report.questions) == ("perfect", 4)
    assert (report.recall_at_5, report.mrr, report.misses) == (1.0, 1.0, [])


def test_a_retriever_that_finds_nothing_scores_zero(questions: list[GoldenQuestion]) -> None:
    report = run_eval(FindsNothing(), questions, name="empty")
    assert (report.recall_at_5, report.mrr) == (0.0, 0.0)
    assert [miss.question.id for miss in report.misses] == ["q1", "q2", "q3", "q4"]
    assert all(miss.top_hits == () for miss in report.misses)


def test_semantic_search_on_the_fixture_library(
    questions: list[GoldenQuestion], sample_pdf_path: Path, sample_html_path: Path
) -> None:
    chunks = chunk_document(clean_pages(PdfLoader().load(sample_pdf_path)), max_words=20)
    chunks += chunk_document(clean_pages(HtmlLoader().load(sample_html_path)), max_words=20)
    retriever = SemanticRetriever(FakeEmbedder())
    retriever.index(chunks)
    report = run_eval(retriever, questions, name="semantic")
    assert report.questions == 4
    assert 0.0 <= report.recall_at_5 <= 1.0 and 0.0 <= report.mrr <= 1.0
    assert all(len(miss.top_hits) <= 3 for miss in report.misses)


def test_no_questions(questions: list[GoldenQuestion]) -> None:
    with pytest.raises(QueryError, match="no questions"):
        run_eval(FindsNothing(), [], name="empty")


def test_recall_at_20_counts_ranks_beyond_the_top_5(questions: list[GoldenQuestion]) -> None:
    """The model reads 20 passages, so rank 15 is useful to `ask` although recall@5 misses it."""

    class RightAnswerAt15(AnswerKey):
        def search(self, query: str, k: int = 5) -> list[SearchHit]:
            wrong = [SearchHit(Chunk(f"w{i}", "other", "x", 0, 1, 1), 1.0, "") for i in range(14)]
            return (wrong + super().search(query, k))[:k]

    report = run_eval(RightAnswerAt15(questions), questions, name="late")
    assert (report.recall_at_5, report.recall_at_20, report.mrr) == (0.0, 1.0, 0.0)
