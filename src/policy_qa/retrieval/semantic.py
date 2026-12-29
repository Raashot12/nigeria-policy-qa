"""Semantic search: find the passages whose MEANING is closest to a question.

Indexing turns every passage into a vector with an ``Embedder`` and keeps the vectors in a
``NumpyVectorStore``. Searching turns the question into a vector the same way and asks the store
for the closest ones. It satisfies the same ``Retriever`` protocol as Stage 1's
``KeywordRetriever``, so either can be used wherever the other is.
"""

from collections.abc import Mapping, Sequence

from policy_qa.core.exceptions import QueryError
from policy_qa.core.interfaces import Embedder
from policy_qa.core.models import Chunk, SearchHit
from policy_qa.retrieval.vector_store import NumpyVectorStore
from policy_qa.text.stats import tokenize


class SemanticRetriever:
    """Searches passages by meaning, using an ``Embedder`` and a ``NumpyVectorStore``."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._store = NumpyVectorStore()
        self._chunks: dict[str, Chunk] = {}  # chunk_id -> chunk, in the order indexed

    @classmethod
    def from_index(
        cls, embedder: Embedder, store: NumpyVectorStore, chunks: Sequence[Chunk]
    ) -> "SemanticRetriever":
        """Rebuild a retriever from a saved index, without embedding the passages again.

        ``store`` must hold one vector per chunk, under the chunk's ``chunk_id``.
        """
        retriever = cls(embedder)
        retriever._store = store
        retriever._chunks = {chunk.chunk_id: chunk for chunk in chunks}
        return retriever

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        """The indexed passages, in the order they were indexed."""
        return tuple(self._chunks.values())

    @property
    def store(self) -> NumpyVectorStore:
        """The vector store, so the index can be saved to disk."""
        return self._store

    def index(self, chunks: Sequence[Chunk], *, headers: Mapping[str, str] | None = None) -> None:
        """Embed every chunk and store its vector, replacing anything indexed before.

        ``headers`` maps a ``doc_id`` to a short header, usually the document's title. When a
        chunk's document has one, the text embedded is ``header + "\\n" + chunk.text``, so the
        vector also carries what the document is (and which year it is about). Results still
        show only the chunk's own text.
        """
        self._store = NumpyVectorStore()
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}
        if chunks:
            headers = headers or {}
            texts = [
                f"{headers[chunk.doc_id]}\n{chunk.text}" if chunk.doc_id in headers else chunk.text
                for chunk in chunks
            ]
            vectors = self._embedder.embed(texts)
            self._store.add(vectors, [chunk.chunk_id for chunk in chunks])

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` passages closest in meaning to ``query``, best first.

        ``score`` is the similarity (the dot product of the two vectors) and ``explanation``
        says ``"similarity 0.71"``. Raises ``QueryError`` if ``k < 1`` or if ``query`` has no
        words (an empty query would still embed to some vector and return meaningless results).
        Returns ``[]`` if nothing has been indexed.
        """
        if k < 1:
            raise QueryError(f"k must be at least 1, got {k}")
        if not tokenize(query):
            raise QueryError(f"The query has no words to search for: {query!r}")
        if not self._chunks:
            return []

        query_vector = self._embedder.embed([query])[0]
        return [
            SearchHit(
                chunk=self._chunks[chunk_id], score=score, explanation=f"similarity {score:.2f}"
            )
            for chunk_id, score in self._store.search(query_vector, k)
        ]
