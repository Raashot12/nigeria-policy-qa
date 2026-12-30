"""Hybrid search: merge several rankings with reciprocal rank fusion (RRF).

Semantic search and BM25 give scores on different scales (a similarity from 0 to 1; a BM25 sum
with no upper limit), so their scores can't simply be added. RRF uses only the *rank* each method
gives a passage: a passage scores 1 / (60 + rank) from every method that found it, and those
add up. A passage near the top of both lists wins, and a passage only one method found still
counts. 60 is the standard constant from the original RRF paper, not tuned to our questions.
"""

from collections.abc import Mapping, Sequence

from policy_qa.core.exceptions import QueryError
from policy_qa.core.interfaces import Retriever
from policy_qa.core.models import Chunk, SearchHit


class HybridRetriever:
    """Combines named retrievers with RRF. Satisfies the ``Retriever`` protocol.

    ``retrievers`` maps a short name ("semantic", "bm25") to a retriever; the names appear in
    each result's explanation, and the first one's order breaks ties.
    """

    def __init__(
        self, retrievers: Mapping[str, Retriever], *, k_rrf: int = 60, depth: int = 100
    ) -> None:
        self._retrievers = dict(retrievers)
        self.k_rrf = k_rrf
        self.depth = depth  # how many results each retriever contributes

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Index ``chunks`` in every retriever."""
        for retriever in self._retrievers.values():
            retriever.index(chunks)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` passages by summed RRF score, best first.

        ``explanation`` lists the rank each retriever gave, e.g. ``"semantic #2, bm25 #5"``.
        Raises ``QueryError`` if ``k < 1``; a retriever's ``QueryError`` (no words) is passed on.
        """
        if k < 1:
            raise QueryError(f"k must be at least 1, got {k}")

        scores: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}  # first time each passage is seen: sets the tie order
        ranks: dict[str, list[str]] = {}
        for name, retriever in self._retrievers.items():
            for rank, hit in enumerate(retriever.search(query, k=self.depth), start=1):
                chunk_id = hit.chunk.chunk_id
                chunks.setdefault(chunk_id, hit.chunk)
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (self.k_rrf + rank)
                ranks.setdefault(chunk_id, []).append(f"{name} #{rank}")

        position = {cid: i for i, cid in enumerate(chunks)}  # first retriever's order first
        best = sorted(chunks, key=lambda cid: (-scores[cid], position[cid]))[:k]
        return [SearchHit(chunks[cid], scores[cid], ", ".join(ranks[cid])) for cid in best]
