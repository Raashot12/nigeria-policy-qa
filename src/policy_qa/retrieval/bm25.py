"""BM25: the classic search-engine keyword score.

Stage 1's keyword search scored a passage by the share of the question's words it contains, so a
rare, telling word ("GIFMIS") counted no more than a common one ("budget"). BM25 improves on that:

- **rare words count more:** a word's weight (its "idf") is high when few passages contain it;
- **repeats help, but less and less:** a word said three times scores more than once, not 3x;
- **long passages are evened out:** a long passage contains more words by chance, so its score is
  scaled down a little.

For each question word w in the passage:
    idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))
where tf is how often w appears in the passage, len the passage's length in words, avg_len the
average length, and idf(w) = ln(1 + (N - df + 0.5) / (df + 0.5)) with N passages, df of them
containing w. k1 = 1.5 and b = 0.75 are the standard values (not tuned to our questions).
"""

import math
from collections import Counter
from collections.abc import Sequence

from policy_qa.core.exceptions import QueryError
from policy_qa.core.models import Chunk, SearchHit
from policy_qa.text.stats import STOPWORDS, tokenize


class BM25Retriever:
    """Keyword search with BM25 scores. Satisfies the ``Retriever`` protocol."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._counts: list[Counter[str]] = []  # every word of each passage (stopwords too)
        self._lengths: list[int] = []  # meaningful words (no stopwords) per passage
        self._df: Counter[str] = Counter()  # how many passages contain each word
        self._avg_length = 0.0

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Count the words of every passage, replacing anything indexed before."""
        self._chunks = list(chunks)
        self._counts = [Counter(tokenize(chunk.text)) for chunk in self._chunks]
        self._lengths = [
            sum(n for word, n in counts.items() if word not in STOPWORDS) for counts in self._counts
        ]
        self._df = Counter(word for counts in self._counts for word in counts)
        self._avg_length = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` passages by BM25 score, best first (ties keep indexing order).

        Stopwords in the query are ignored, unless the query has nothing else. Only passages
        that contain a query word are returned. Raises ``QueryError`` if ``k < 1`` or the query
        has no words.
        """
        if k < 1:
            raise QueryError(f"k must be at least 1, got {k}")
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            raise QueryError(f"The query has no words to search for: {query!r}")
        meaningful = [term for term in terms if term not in STOPWORDS]
        if meaningful:
            terms = meaningful

        n = len(self._chunks)
        results: list[tuple[float, int, list[str]]] = []
        for position, counts in enumerate(self._counts):
            matched = [term for term in terms if term in counts]
            if not matched:
                continue
            length_factor = 1 - self.b + self.b * self._lengths[position] / (self._avg_length or 1)
            score = 0.0
            for term in matched:
                df = self._df[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                tf = counts[term]
                score += idf * tf * (self.k1 + 1) / (tf + self.k1 * length_factor)
            results.append((score, position, matched))

        results.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchHit(self._chunks[pos], score, "bm25 matched: " + ", ".join(matched))
            for score, pos, matched in results[:k]
        ]
