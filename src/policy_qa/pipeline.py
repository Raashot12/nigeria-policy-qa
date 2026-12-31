"""Wires the components together into end-to-end workflows.

Each function here is a short, readable recipe that calls the building blocks in order:

    load_document -> prepare_chunks (clean, then split) -> KeywordRetriever -> hits
    load_budget_data -> (to_real_terms) -> top_n / change_between / share_of_total
    build_index: sources -> PdfLoader / HtmlLoader -> clean_pages -> chunk_document
                 -> SemanticRetriever (embed) -> saved index in data/index/
    load_index -> retriever_for (semantic or keyword) -> search -> hits
    ask: load_engine -> ask_loaded
    ask_loaded: search (20 passages) -> below threshold? "Not found" (no model call)
         -> build_prompt -> LLMClient.generate -> check_answer -> Answer

The CLI and the web app call these functions instead of the building blocks
directly, so the order of steps is defined in exactly one place.
"""

import importlib
import importlib.util
import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from policy_qa.config import Settings
from policy_qa.core.exceptions import DataValidationError, QueryError
from policy_qa.core.interfaces import Embedder, LLMClient, Retriever
from policy_qa.core.models import Answer, Chunk, Document, SearchHit
from policy_qa.generation.answer import check_answer
from policy_qa.generation.llm import ANSWER_MAX_TOKENS, ClaudeClient
from policy_qa.generation.prompts import NOT_FOUND, build_prompt
from policy_qa.ingest.corpus import SourceEntry, file_sha256, load_sources
from policy_qa.ingest.html_loader import HtmlLoader
from policy_qa.ingest.pdf_loader import PdfLoader
from policy_qa.ingest.tabular import load_budget, load_year_facts
from policy_qa.ingest.text_loader import TextLoader
from policy_qa.retrieval.bm25 import BM25Retriever
from policy_qa.retrieval.embeddings import SentenceTransformerEmbedder
from policy_qa.retrieval.hybrid import HybridRetriever
from policy_qa.retrieval.keyword import KeywordRetriever
from policy_qa.retrieval.semantic import SemanticRetriever
from policy_qa.retrieval.vector_store import NumpyVectorStore
from policy_qa.text.chunking import chunk_document
from policy_qa.text.cleaning import clean_pages, clean_text
from policy_qa.text.sentences import split_sentences
from policy_qa.text.stats import count_words, tokenize, word_frequencies

logger = logging.getLogger(__name__)

BUDGET_FILE = "fg_budget_by_ministry_2024_2026.csv"
YEAR_FACTS_FILE = "year_facts.csv"
SOURCES_FILE = "sources.csv"
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"

Backend = Literal["semantic", "keyword", "bm25", "hybrid", "langchain"]
BACKENDS: tuple[Backend, ...] = ("keyword", "semantic", "bm25", "hybrid")

# Bump when cleaning, chunking or the index files change, so every older index is out of date.
INDEX_FORMAT = 1
OUT_OF_DATE = "the index is out of date: run policy-qa index"


@dataclass(frozen=True)
class WordStatistics:
    """Summary numbers for one document."""

    total_words: int
    unique_words: int
    top_words: tuple[tuple[str, int], ...]


def load_document(path: Path) -> Document:
    """Load a ``.txt`` file. Raises ``DocumentLoadError`` if it is missing or empty."""
    document = TextLoader().load(path)
    logger.debug("Loaded %s (%d characters)", document.source, len(document.text))
    return document


def prepare_chunks(document: Document) -> list[Chunk]:
    """Clean the document's text and split it into sentence chunks.

    Chunk offsets (``start_char``/``end_char``) refer to the CLEANED text,
    ``clean_text(document.text)``, not to the raw file.
    """
    chunks = split_sentences(clean_text(document.text), document.doc_id)
    logger.debug("Split %s into %d sentences", document.doc_id, len(chunks))
    return chunks


def keyword_search(document: Document, query: str, k: int = 5) -> list[SearchHit]:
    """Return up to ``k`` sentences of ``document`` that best match ``query``.

    Raises ``ValueError`` if the query has no words or ``k < 1``.
    """
    retriever = KeywordRetriever()
    retriever.index(prepare_chunks(document))
    return retriever.search(query, k=k)


def word_statistics(document: Document, top_n: int | None = 20) -> WordStatistics:
    """Count the document's words and find its most frequent meaningful words."""
    text = clean_text(document.text)
    return WordStatistics(
        total_words=count_words(text),
        unique_words=len(set(tokenize(text))),
        top_words=tuple(word_frequencies(text, top_n=top_n)),
    )


def load_budget_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the curated budget and year facts from ``<data_dir>/curated/``.

    Returns ``(budget, facts)``. Raises ``DataValidationError`` if either file is missing or
    fails validation (see ``policy_qa.ingest.tabular``).
    """
    curated = data_dir / "curated"
    budget = load_budget(curated / BUDGET_FILE)
    facts = load_year_facts(curated / YEAR_FACTS_FILE)
    logger.debug("Loaded %d budget rows and %d years of facts", len(budget), len(facts))
    return budget, facts


# --- Stage 3: the document library's search index ---------------------------------------------


@dataclass(frozen=True)
class IndexSummary:
    """What ``build_index`` read: documents, pages and passages."""

    documents: int
    pages: int
    chunks: int


@dataclass(frozen=True)
class LoadedIndex:
    """A saved index, ready to search. ``titles`` and ``formats`` are keyed by ``doc_id``."""

    chunks: tuple[Chunk, ...]
    semantic: SemanticRetriever
    titles: dict[str, str]
    formats: dict[str, str]
    settings: Settings


def make_embedder(settings: Settings) -> Embedder:
    """The embedding model named in the settings (tests replace this with ``FakeEmbedder``)."""
    return SentenceTransformerEmbedder(settings.embedding_model)


def build_index(settings: Settings) -> IndexSummary:
    """Read every document in the library, cut it into passages, embed them and save the index.

    The manifest (which records the model, the chunk settings and each document's checksum) is
    written last, so an index that was interrupted halfway counts as "no index yet".
    """
    sources = load_sources(settings.corpus_dir / SOURCES_FILE)
    index_dir = settings.index_dir
    (index_dir / MANIFEST_FILE).unlink(missing_ok=True)

    chunks: list[Chunk] = []
    pages = 0
    for entry in sources:
        path = settings.raw_corpus_dir / entry.filename
        if path.is_file() and file_sha256(path) != entry.sha256:
            raise DataValidationError(
                f"{entry.filename} does not match its checksum in sources.csv: "
                "run scripts/fetch_corpus.py"
            )
        loader = PdfLoader() if entry.format == "pdf" else HtmlLoader()
        document = clean_pages(loader.load(path))
        pages += len(document.pages)
        chunks += chunk_document(
            document,
            max_words=settings.chunk_max_words,
            overlap_sentences=settings.chunk_overlap_sentences,
        )
        logger.info("Read %s (%d page(s))", entry.doc_id, len(document.pages))

    semantic = SemanticRetriever(make_embedder(settings))
    headers = {entry.doc_id: entry.title for entry in sources} if settings.passage_headers else {}
    semantic.index(chunks, headers=headers)

    semantic.store.save(index_dir)
    lines = (json.dumps(asdict(chunk)) for chunk in chunks)
    (index_dir / CHUNKS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = json.dumps(_manifest(settings, sources), indent=2)
    (index_dir / MANIFEST_FILE).write_text(manifest, encoding="utf-8")
    return IndexSummary(documents=len(sources), pages=pages, chunks=len(chunks))


def load_index(settings: Settings) -> LoadedIndex:
    """Load the saved index, refusing one that is missing or no longer matches the library.

    Raises ``DataValidationError("no index yet: run policy-qa index")`` when there is no index,
    and ``DataValidationError("the index is out of date: run policy-qa index")`` when:
    - the model, a chunk setting, the passage headers or the index format changed;
    - ``sources.csv`` records a different checksum, or a document on disk no longer matches it
      (a document that isn't on disk is not checked: the index can be searched without them);
    - the index files are damaged or don't match each other.
    """
    index_dir = settings.index_dir
    manifest_path = index_dir / MANIFEST_FILE
    if not manifest_path.is_file():
        raise DataValidationError("no index yet: run policy-qa index")
    sources = load_sources(settings.corpus_dir / SOURCES_FILE)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        lines = (index_dir / CHUNKS_FILE).read_text(encoding="utf-8").splitlines()
        chunks = tuple(Chunk(**json.loads(line)) for line in lines if line)
        store = NumpyVectorStore.load(index_dir)
    except (OSError, ValueError, TypeError, DataValidationError):
        raise DataValidationError(OUT_OF_DATE) from None
    if manifest != _manifest(settings, sources) or store.ids != tuple(c.chunk_id for c in chunks):
        raise DataValidationError(OUT_OF_DATE)
    for entry in sources:
        path = settings.raw_corpus_dir / entry.filename
        if path.is_file() and file_sha256(path) != entry.sha256:
            raise DataValidationError(OUT_OF_DATE)

    return LoadedIndex(
        chunks=chunks,
        semantic=SemanticRetriever.from_index(make_embedder(settings), store, chunks),
        titles={entry.doc_id: entry.title for entry in sources},
        formats={entry.doc_id: entry.format for entry in sources},
        settings=settings,
    )


def retriever_for(index: LoadedIndex, backend: Backend) -> Retriever:
    """A retriever over the index's passages.

    ``semantic`` (meaning), ``keyword`` (Stage 1's share of words), ``bm25`` (keywords, rare
    words counting more) or ``hybrid`` (semantic and BM25 merged by rank fusion). The keyword
    methods are built in memory from the saved passages; semantic is never re-embedded.
    ``langchain`` is LangChain's hybrid search over its own index (Stage 3b).
    """
    if backend == "langchain":
        return langchain_retriever(index.settings)
    if backend == "semantic":
        return index.semantic
    if backend == "keyword":
        keyword = KeywordRetriever()
        keyword.index(index.chunks)
        return keyword
    bm25 = BM25Retriever()
    bm25.index(index.chunks)
    if backend == "bm25":
        return bm25
    return HybridRetriever({"semantic": index.semantic, "bm25": bm25})


def find(question: str, k: int, backend: Backend, settings: Settings) -> list[SearchHit]:
    """Search the saved index for ``question`` with the chosen backend.

    ``langchain`` needs only its own index, not ours.
    """
    if backend == "langchain":
        return langchain_retriever(settings).search(question, k=k)
    return retriever_for(load_index(settings), backend).search(question, k=k)


def document_labels(settings: Settings) -> tuple[dict[str, str], dict[str, str]]:
    """The library's titles and formats, each keyed by ``doc_id`` (from ``sources.csv``)."""
    sources = load_sources(settings.corpus_dir / SOURCES_FILE)
    return {s.doc_id: s.title for s in sources}, {s.doc_id: s.format for s in sources}


def _manifest(settings: Settings, sources: list[SourceEntry]) -> dict[str, Any]:
    """What an index depends on: if any of it changes, the index must be built again."""
    manifest: dict[str, Any] = {
        "index_format": INDEX_FORMAT,
        "embedding_model": settings.embedding_model,
        "chunk_max_words": settings.chunk_max_words,
        "chunk_overlap_sentences": settings.chunk_overlap_sentences,
        "passage_headers": settings.passage_headers,
        "documents": {entry.doc_id: entry.sha256 for entry in sources},
    }
    if settings.passage_headers:  # the titles are embedded, so they are part of the index
        manifest["titles"] = {entry.doc_id: entry.title for entry in sources}
    return manifest


# --- Stage 3 part 2: answers with citations ------------------------------------------------------


def make_llm(settings: Settings) -> LLMClient:
    """The model named in the settings (tests replace this with ``FakeLLM``)."""
    return ClaudeClient(settings.llm_model, settings.llm_effort)


@dataclass(frozen=True)
class AnswerEngine:
    """Everything needed to answer questions except the model, loaded once and used many times."""

    index: LoadedIndex
    search: Retriever


def load_engine(settings: Settings) -> AnswerEngine:
    """Load our own index and build its search. Raises ``DataValidationError`` as ``load_index``."""
    index = load_index(settings)
    return AnswerEngine(index, retriever_for(index, settings.search_method))


def ask_loaded(question: str, engine: AnswerEngine, llm: LLMClient) -> Answer:
    """Answer ``question`` with an engine already in memory, by the same rules as ``ask``.

    The web app uses it to load the index once instead of at every question.
    """
    _require_words(question)
    index, settings = engine.index, engine.index.settings
    # The "not found" threshold always uses the best semantic similarity: other methods' scores
    # (BM25 sums, rank-fusion scores) aren't on the same 0-1 scale.
    best = index.semantic.search(question, k=1)
    if not best or best[0].score < settings.answer_min_similarity:
        return Answer(question, NOT_FOUND, (), tuple(best), "not_found")
    hits = engine.search.search(question, k=settings.answer_passages)

    prompt = build_prompt(question, hits, index.titles, index.formats)
    reply = llm.generate(prompt, max_tokens=ANSWER_MAX_TOKENS)
    return check_answer(question, reply, hits, titles=index.titles)


def _require_words(question: str) -> None:
    if not tokenize(question):
        raise QueryError(f"The question has no words to search for: {question!r}")


def ask(question: str, settings: Settings) -> Answer:
    """Answer ``question`` from the library, with checked citations, or say it isn't there.

    ``settings.backend`` chooses between our own pipeline and the LangChain version.

    The model is only called when the best passage is at least ``answer_min_similarity`` similar
    to the question, so a question the library clearly can't answer costs nothing.
    Raises ``QueryError`` for a question with no words (before any search or model call),
    ``DataValidationError`` for a missing or out-of-date index, and ``LLMError`` when the model
    can't be reached.
    """
    _require_words(question)  # before the slow work of loading an index
    if settings.backend == "langchain":
        answer: Answer = langchain_part("chain").ask_langchain(question, settings)
        return answer
    return ask_loaded(question, load_engine(settings), make_llm(settings))


def best_passage_search(settings: Settings) -> Callable[[str], list[SearchHit]]:
    """The search behind the "not found" threshold: it gives the one most similar passage."""
    if settings.backend == "langchain":
        chain, store = langchain_part("chain"), _langchain_store(settings)
        return lambda question: chain.best_passage(store, question)
    semantic = load_index(settings).semantic
    return lambda question: semantic.search(question, k=1)


# --- Stage 3b: the LangChain version -------------------------------------------------------------


def langchain_retriever(settings: Settings) -> Retriever:
    """LangChain's hybrid search over its own saved index."""
    retriever: Retriever = langchain_part("retriever").LangChainRetriever(
        _langchain_store(settings)
    )
    return retriever


def _langchain_store(settings: Settings) -> Any:
    index = langchain_part("index")
    return index.load_langchain_index(settings, index.make_embeddings(settings))


def has_langchain_index(settings: Settings) -> bool:
    """Whether ``policy-qa index --langchain`` has been run and LangChain is installed."""
    built = (settings.index_dir / "langchain" / MANIFEST_FILE).is_file()
    return built and importlib.util.find_spec("langchain_core") is not None


def langchain_part(name: str) -> Any:
    """Import ``integrations.langchain.<name>``, the only code allowed to use LangChain.

    The import is dynamic because LangChain is an optional extra: nothing else needs it.
    """
    try:
        return importlib.import_module(f"policy_qa.integrations.langchain.{name}")
    except ModuleNotFoundError as error:
        if (error.name or "").startswith(("langchain", "rank_bm25")):
            raise QueryError("LangChain isn't installed: run uv sync --extra langchain") from None
        raise
