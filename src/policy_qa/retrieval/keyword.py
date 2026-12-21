"""Keyword search: rank chunks by how many of the query's words they contain."""

from collections import Counter
from collections.abc import Sequence

from policy_qa.core.exceptions import QueryError
from policy_qa.core.models import Chunk, SearchHit
from policy_qa.text.stats import STOPWORDS, tokenize


class KeywordRetriever:
    """A simple, fully explainable search engine. Stage 3 swaps in semantic search.

    It fits the ``Retriever`` slot: call ``index`` once with the chunks, then ``search``
    as many times as you like.
    """

    def __init__(self) -> None:
        # Each indexed chunk, paired with how often each of its words appears.
        self._indexed: list[tuple[Chunk, Counter[str]]] = []

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Remember ``chunks`` for searching, replacing anything indexed before.

        Each chunk is tokenized once, here, so ``search`` never re-reads the text.
        """
        self._indexed = [(chunk, Counter(tokenize(chunk.text))) for chunk in chunks]

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` hits for ``query``, best first.

        - Query terms are ``tokenize(query)`` with duplicates removed, keeping their order.
          Stopwords are dropped, unless every term is a stopword.
        - A chunk matches when at least one term is one of its tokens (whole words only, so
          "education" does not match "educational").
        - ``score`` = matched distinct terms / distinct query terms (from 0.0 to 1.0).
        - Order: score (high first), then total times the matched terms occur in the chunk
          (high first), then the order the chunks were indexed in.
        - ``explanation`` = ``"matched: "`` + the matched terms, in query order, joined by ", ".
        - Raise ``QueryError`` (a ``ValueError``) if the query has no words or ``k < 1``.
        - Return ``[]`` if nothing has been indexed yet, or nothing matches.
        """
        if k < 1:
            raise QueryError(f"k must be at least 1, got {k}")

        # The query's words, lowercased, duplicates removed, original order kept.
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            raise QueryError(f"The query has no words to search for: {query!r}")

        # Ignore filler words ("the", "and"), unless the query has nothing else.
        meaningful = [term for term in terms if term not in STOPWORDS]
        if meaningful:
            terms = meaningful

        # (score, occurrences, position, hit) for every chunk that matches.
        results: list[tuple[float, int, int, SearchHit]] = []

        for position, (chunk, word_counts) in enumerate(self._indexed):
            matched = [term for term in terms if term in word_counts]
            if not matched:
                continue
            score = len(matched) / len(terms)
            occurrences = sum(word_counts[term] for term in matched)
            explanation = "matched: " + ", ".join(matched)
            hit = SearchHit(chunk=chunk, score=score, explanation=explanation)
            results.append((score, occurrences, position, hit))

        # Best score first, then most occurrences, then the order they were indexed in.
        results.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [hit for _, _, _, hit in results[:k]]
