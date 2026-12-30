"""Score search engines on the golden questions: ``run_eval`` for one retriever, ``evaluate``
for the saved index and its golden set, as ``policy-qa eval`` runs it."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from policy_qa import pipeline
from policy_qa.config import Settings
from policy_qa.core.exceptions import QueryError
from policy_qa.core.interfaces import Retriever
from policy_qa.core.models import SearchHit
from policy_qa.evaluation.dataset import GoldenQuestion, load_golden
from policy_qa.evaluation.metrics import first_correct_rank, mrr, recall_at_k
from policy_qa.ingest.corpus import load_sources

SEARCH_DEPTH = 20  # results fetched per question: as many passages as `ask` gives the model
MRR_CUTOFF = 10  # MRR counts ranks up to 10
SHOWN_PER_MISS = 3  # results kept to show what was found instead


@dataclass(frozen=True)
class Miss:
    """A question whose right page wasn't in the top 5, and what came top instead."""

    question: GoldenQuestion
    top_hits: tuple[SearchHit, ...]


@dataclass(frozen=True)
class EvalReport:
    """One retriever's scores on a set of questions."""

    name: str
    questions: int
    recall_at_5: float
    recall_at_20: float
    mrr: float
    misses: list[Miss] = field(default_factory=list)


def run_eval(retriever: Retriever, questions: Sequence[GoldenQuestion], *, name: str) -> EvalReport:
    """Ask ``retriever`` every question and score where the right page was ranked."""
    if not questions:
        raise QueryError("no questions to score")
    ranks: list[int | None] = []
    misses: list[Miss] = []
    for question in questions:
        hits = retriever.search(question.question, k=SEARCH_DEPTH)
        rank = first_correct_rank(hits, question)
        ranks.append(rank)
        if rank is None or rank > 5:
            misses.append(Miss(question, tuple(hits[:SHOWN_PER_MISS])))
    return EvalReport(
        name=name,
        questions=len(questions),
        recall_at_5=recall_at_k(ranks, k=5),
        recall_at_20=recall_at_k(ranks, k=SEARCH_DEPTH),
        mrr=mrr(ranks, cutoff=MRR_CUTOFF),
        misses=misses,
    )


def evaluate(
    settings: Settings, backends: Sequence[pipeline.Backend], split: str
) -> list[EvalReport]:
    """Score each backend on the golden questions of ``split`` ("dev" or "test")."""
    if split not in ("dev", "test"):
        raise QueryError(f"split must be dev or test, not {split!r}")
    index = pipeline.load_index(settings)
    sources = load_sources(settings.corpus_dir / pipeline.SOURCES_FILE)
    questions = [q for q in load_golden(settings.golden_path, sources) if q.split == split]
    return [
        run_eval(pipeline.retriever_for(index, backend), questions, name=backend)
        for backend in backends
    ]
