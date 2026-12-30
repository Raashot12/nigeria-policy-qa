"""LangChain's hybrid search behind our ``Retriever`` protocol, so our evaluation can score it.

``EnsembleRetriever`` merges a vector search and ``BM25Retriever`` with weighted reciprocal rank
fusion, the same idea as our ``HybridRetriever``. LangChain's own choices are kept where it has
them, because they are part of what is being compared: its BM25 splits text on spaces, without
lower-casing or dropping stopwords, and always returns its full quota of passages, even ones that
match no word of the question.
"""

from collections.abc import Sequence

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from policy_qa.core.exceptions import QueryError
from policy_qa.core.models import Chunk, SearchHit
from policy_qa.integrations.langchain.index import stored_passages
from policy_qa.text.stats import tokenize

DEPTH = 100  # passages each of the two searches contributes, as in our own hybrid search


class LangChainRetriever:
    """Searches a LangChain vector store and BM25 together. Satisfies ``Retriever``."""

    def __init__(self, store: InMemoryVectorStore) -> None:
        self._use(store)

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Embed and index ``chunks``, replacing anything indexed before."""
        store = InMemoryVectorStore(self.store.embedding)
        docs = [
            Document(
                page_content=c.text,
                metadata={"doc_id": c.doc_id, "page": c.page, "chunk_id": c.chunk_id},
            )
            for c in chunks
        ]
        store.add_documents(docs, ids=[c.chunk_id for c in chunks])
        self._use(store)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` passages, best first. The score is only 1 / rank: LangChain's
        ensemble doesn't report one. Raises ``QueryError`` if ``k < 1`` or there are no words."""
        if k < 1:
            raise QueryError(f"k must be at least 1, got {k}")
        if not tokenize(query):
            raise QueryError(f"The query has no words to search for: {query!r}")
        if self._ensemble is None:
            return []
        docs = self._ensemble.invoke(query)[:k]
        return [
            SearchHit(to_chunk(doc), 1 / rank, f"langchain ensemble #{rank}")
            for rank, doc in enumerate(docs, start=1)
        ]

    def _use(self, store: InMemoryVectorStore) -> None:
        self.store = store
        self._ensemble: EnsembleRetriever | None = None
        passages = stored_passages(store)
        if passages:
            self._ensemble = EnsembleRetriever(
                retrievers=[
                    store.as_retriever(search_kwargs={"k": DEPTH}),
                    BM25Retriever.from_documents(passages, k=DEPTH),
                ],
                weights=[0.5, 0.5],
                # By default passages with the same text count as one, even on different pages:
                # telling them apart by id keeps every page citable.
                id_key="chunk_id",
            )


def to_chunk(doc: Document) -> Chunk:
    """Our ``Chunk`` for a LangChain passage."""
    text, meta = doc.page_content, doc.metadata
    return Chunk(meta["chunk_id"], meta["doc_id"], text, 0, len(text), meta["page"])
