"""Keyword search: rank chunks by how many of the query's words they contain.

YOUR TASK (Stage 1, Task 7): implement ``KeywordRetriever`` until every test in
``tests/unit/retrieval/test_keyword.py`` passes. Run them with:

    uv run pytest tests/unit/retrieval -v
"""

from collections.abc import Sequence

from policy_qa.core.models import Chunk, SearchHit


class KeywordRetriever:
    """A simple, fully explainable search engine. Stage 3 swaps in semantic search.

    It fits the ``Retriever`` slot: call ``index`` once with the chunks, then ``search``
    as many times as you like.
    """

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Remember ``chunks`` for searching, replacing anything indexed before.

        Tip: tokenize each chunk's text here, ONCE, and store the tokens next to the chunk,
        so ``search`` doesn't have to re-tokenize every chunk on every query.
        """
        raise NotImplementedError("Task 7: implement index")

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` hits for ``query``, best first.

        - Query terms are ``tokenize(query)`` with duplicates removed, keeping their order.
        - A chunk matches when at least one term is one of its tokens (whole words only, so
          "education" does not match "educational").
        - ``score`` = matched distinct terms / distinct query terms (from 0.0 to 1.0).
        - Order: score (high first), then total times the matched terms occur in the chunk
          (high first), then the order the chunks were indexed in.
        - ``explanation`` = ``"matched: "`` + the matched terms, in query order, joined by ", ".
        - Raise ``ValueError`` if the query has no words or ``k < 1``.
        - Return ``[]`` if nothing has been indexed yet, or nothing matches.
        """
        raise NotImplementedError("Task 7: implement search")
