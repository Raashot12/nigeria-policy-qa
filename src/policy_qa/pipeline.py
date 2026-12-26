"""Wires the components together into end-to-end workflows.

Each function here is a short, readable recipe that calls the building blocks in order:

    load_document -> prepare_chunks (clean, then split) -> KeywordRetriever -> hits
    load_budget_data -> (to_real_terms) -> top_n / change_between / share_of_total

The CLI (and, in Stage 4, the web app) call these functions instead of the building blocks
directly, so the order of steps is defined in exactly one place.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from policy_qa.core.models import Chunk, Document, SearchHit
from policy_qa.ingest.tabular import load_budget, load_year_facts
from policy_qa.ingest.text_loader import TextLoader
from policy_qa.retrieval.keyword import KeywordRetriever
from policy_qa.text.cleaning import clean_text
from policy_qa.text.sentences import split_sentences
from policy_qa.text.stats import count_words, tokenize, word_frequencies

logger = logging.getLogger(__name__)

BUDGET_FILE = "fg_budget_by_ministry_2024_2026.csv"
YEAR_FACTS_FILE = "year_facts.csv"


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
