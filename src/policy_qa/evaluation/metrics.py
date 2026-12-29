"""How good is search? Two standard scores, computed from where the right answer was ranked.

For each golden question we find the rank of the first result that is right (right document AND
right page): 1 means the top result, ``None`` means none of the results was right.

- recall@k: the share of questions whose right answer is somewhere in the top k results.
  "How often does the answer make it onto the first screen?"
- MRR (mean reciprocal rank): the average of 1/rank (1 for first place, 0.5 for second, 0.33
  for third ... 0 for a miss). "How close to the top is it, on average?"
"""

from collections.abc import Sequence

from policy_qa.core.exceptions import QueryError
from policy_qa.core.models import SearchHit
from policy_qa.evaluation.dataset import GoldenQuestion


def is_correct(hit: SearchHit, question: GoldenQuestion) -> bool:
    """A hit is right when it comes from the expected document AND one of the expected pages,
    or from one of the other places the question accepts (``question.also``)."""
    places = ((question.doc_id, question.pages), *question.also)
    return any(hit.chunk.doc_id == doc_id and hit.chunk.page in pages for doc_id, pages in places)


def first_correct_rank(hits: Sequence[SearchHit], question: GoldenQuestion) -> int | None:
    """The 1-based rank of the first right hit, or ``None`` if no hit is right."""
    for rank, hit in enumerate(hits, start=1):
        if is_correct(hit, question):
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    """The share of questions whose first right hit is ranked ``k`` or better."""
    _check(ranks)
    return sum(1 for rank in ranks if rank is not None and rank <= k) / len(ranks)


def reciprocal_rank(rank: int | None, cutoff: int = 10) -> float:
    """``1 / rank``, or 0.0 for a miss or a rank beyond ``cutoff``."""
    if rank is None or rank > cutoff:
        return 0.0
    return 1 / rank


def mrr(ranks: Sequence[int | None], cutoff: int = 10) -> float:
    """The mean of ``reciprocal_rank`` over all questions."""
    _check(ranks)
    return sum(reciprocal_rank(rank, cutoff) for rank in ranks) / len(ranks)


def _check(ranks: Sequence[int | None]) -> None:
    if not ranks:
        raise QueryError("no questions to score")
