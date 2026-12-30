"""LangChain's version of the search index: load, split, embed, save, and load again.

It does what ``pipeline.build_index`` and ``load_index`` do, with LangChain's own parts:
``PyPDFLoader`` reads the PDFs, ``RecursiveCharacterTextSplitter`` cuts each page into passages,
and ``InMemoryVectorStore`` keeps the vectors. It is saved in ``data/index/langchain/``, apart
from our own index. Two deliberate differences from a stock LangChain setup:

- the two State House web pages are read by our ``HtmlLoader``, because LangChain's web loaders
  would keep the site's menus and sidebars;
- each page is split on its own, so every passage keeps the page number its citation needs.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from policy_qa.config import Settings
from policy_qa.core.exceptions import DataValidationError, ModelLoadError
from policy_qa.ingest.corpus import SourceEntry, file_sha256, load_sources
from policy_qa.ingest.html_loader import HtmlLoader

CHUNK_SIZE = 500  # characters: about our 80 words (LangChain's default is 4,000)
CHUNK_OVERLAP = 100
INDEX_FORMAT = 1  # bump when loading or splitting changes, so older indexes are refused
NO_INDEX = "no LangChain index yet: run policy-qa index --langchain"
OUT_OF_DATE = "the LangChain index is out of date: run policy-qa index --langchain"


@dataclass(frozen=True)
class LangChainIndexSummary:
    """What was indexed: documents, pages and passages."""

    documents: int
    pages: int
    chunks: int


def load_documents(settings: Settings) -> list[Document]:
    """One LangChain ``Document`` per PDF page or web page, with ``doc_id`` and 1-based ``page``."""
    docs: list[Document] = []
    for entry in _sources(settings):
        path = settings.raw_corpus_dir / entry.filename
        if not path.is_file():
            raise DataValidationError(f"File not found: {path}")
        if file_sha256(path) != entry.sha256:
            raise DataValidationError(
                f"{entry.filename} does not match its checksum in sources.csv: "
                "run scripts/fetch_corpus.py"
            )
        if entry.format == "html":
            pages = [(1, HtmlLoader().load(path).text)]
        else:  # PyPDFLoader counts pages from 0; citations count from 1
            pages = [
                (d.metadata["page"] + 1, d.page_content) for d in PyPDFLoader(str(path)).load()
            ]
        docs += [
            Document(page_content=text, metadata={"doc_id": entry.doc_id, "page": page})
            for page, text in pages
        ]
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    """Cut each page into passages of at most ``CHUNK_SIZE`` characters. Blank pages give none."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    passages: list[Document] = []
    for doc in docs:
        for n, passage in enumerate(splitter.split_documents([doc])):
            chunk_id = f"{doc.metadata['doc_id']}:p{doc.metadata['page']}:lc{n}"
            passage.metadata["chunk_id"] = chunk_id
            passages.append(passage)
    return passages


def make_embeddings(settings: Settings) -> Embeddings:
    """The same MiniLM model as our own index, through LangChain (local copy first)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    def load(**options: Any) -> Embeddings:
        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu", **options},
            encode_kwargs={"normalize_embeddings": True},
        )

    try:
        return load(local_files_only=True)
    except OSError:  # not downloaded yet
        pass
    try:
        return load()
    except Exception as error:
        raise ModelLoadError(
            f"could not load the embedding model {settings.embedding_model!r} "
            f"({type(error).__name__}): the first run needs the internet"
        ) from None


def build_langchain_index(settings: Settings, embeddings: Embeddings) -> LangChainIndexSummary:
    """Read, split and embed the library, and save it. The manifest is written last, so an
    interrupted build counts as "no index yet"."""
    sources = _sources(settings)
    docs = load_documents(settings)
    passages = split_documents(docs)

    folder = _folder(settings)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").unlink(missing_ok=True)
    store = InMemoryVectorStore(embeddings)
    store.add_documents(passages, ids=[p.metadata["chunk_id"] for p in passages])
    store.dump(str(folder / "store.json"))
    manifest = json.dumps(_manifest(settings, sources), indent=2)
    (folder / "manifest.json").write_text(manifest, encoding="utf-8")
    return LangChainIndexSummary(len(sources), len(docs), len(passages))


def load_langchain_index(settings: Settings, embeddings: Embeddings) -> InMemoryVectorStore:
    """Load the saved index, refusing one that is missing, damaged or out of date.

    As with our own index, a document that isn't on disk isn't checked.
    """
    folder = _folder(settings)
    if not (folder / "manifest.json").is_file():
        raise DataValidationError(NO_INDEX)
    sources = _sources(settings)
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        store = InMemoryVectorStore.load(str(folder / "store.json"), embeddings)
    except (OSError, ValueError, KeyError, TypeError):
        raise DataValidationError(OUT_OF_DATE) from None
    changed = any(
        path.is_file() and file_sha256(path) != entry.sha256
        for entry in sources
        for path in [settings.raw_corpus_dir / entry.filename]
    )
    if changed or manifest != _manifest(settings, sources):
        raise DataValidationError(OUT_OF_DATE)
    return store


def stored_passages(store: InMemoryVectorStore) -> list[Document]:
    """Every passage in the store, in the order it was indexed (BM25 is built from these)."""
    return [
        Document(page_content=item["text"], metadata=item["metadata"])
        for item in store.store.values()
    ]


def _sources(settings: Settings) -> list[SourceEntry]:
    return load_sources(settings.corpus_dir / "sources.csv")


def _folder(settings: Settings) -> Path:
    return settings.index_dir / "langchain"


def _manifest(settings: Settings, sources: list[SourceEntry]) -> dict[str, Any]:
    return {
        "index_format": INDEX_FORMAT,
        "embedding_model": settings.embedding_model,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "documents": {entry.doc_id: entry.sha256 for entry in sources},
    }
