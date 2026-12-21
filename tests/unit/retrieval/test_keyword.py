"""Spec tests for KeywordRetriever. Together, these tests define what "correct" means for Task 7."""

from pathlib import Path

import pytest

from policy_qa.core.exceptions import PolicyQAError, QueryError
from policy_qa.core.interfaces import Retriever
from policy_qa.core.models import Chunk, SearchHit
from policy_qa.retrieval.keyword import KeywordRetriever
from policy_qa.text.cleaning import clean_text
from policy_qa.text.sentences import split_sentences


def make_chunks(*sentences: str) -> list[Chunk]:
    return [
        Chunk(chunk_id=f"d:s{i}", doc_id="d", text=s, start_char=0, end_char=len(s))
        for i, s in enumerate(sentences)
    ]


def hit_texts(hits: list[SearchHit]) -> list[str]:
    return [h.chunk.text for h in hits]


@pytest.fixture
def retriever() -> KeywordRetriever:
    r = KeywordRetriever()
    r.index(
        make_chunks(
            "We fund education.",
            "Inflation is falling.",
            "Education and inflation both matter.",
            "Educational reforms.",
        )
    )
    return r


def test_single_term(retriever: KeywordRetriever) -> None:
    assert hit_texts(retriever.search("inflation")) == [
        "Inflation is falling.",
        "Education and inflation both matter.",
    ]


def test_full_matches_rank_first(retriever: KeywordRetriever) -> None:
    hits = retriever.search("education inflation")
    assert hits[0].chunk.text == "Education and inflation both matter."
    assert hits[0].score == 1.0
    assert len(hits) == 3
    assert all(h.score == 0.5 for h in hits[1:])


def test_case_and_punctuation_in_query(retriever: KeywordRetriever) -> None:
    assert hit_texts(retriever.search("EDUCATION,")) == [
        "We fund education.",
        "Education and inflation both matter.",
    ]


def test_whole_word_only(retriever: KeywordRetriever) -> None:
    assert "Educational reforms." not in hit_texts(retriever.search("education"))


def test_explanation(retriever: KeywordRetriever) -> None:
    hits = retriever.search("inflation education")
    assert hits[0].explanation == "matched: inflation, education"
    assert hits[1].explanation == "matched: education"  # "We fund education." comes next


def test_duplicate_query_words_count_once(retriever: KeywordRetriever) -> None:
    hit = retriever.search("inflation inflation")[0]
    assert hit.score == 1.0
    assert hit.explanation == "matched: inflation"


def test_stopwords_in_the_query_are_ignored(retriever: KeywordRetriever) -> None:
    """A filler word like "and" must not turn "no matches" into a false hit."""
    assert retriever.search("spaceship and") == []


def test_stopwords_do_not_lower_the_score(retriever: KeywordRetriever) -> None:
    hit = retriever.search("the inflation")[0]
    assert hit.score == 1.0
    assert hit.explanation == "matched: inflation"


def test_query_of_only_stopwords_still_searches(retriever: KeywordRetriever) -> None:
    """If EVERY query word is a stopword, search for them anyway rather than refuse."""
    assert hit_texts(retriever.search("and")) == ["Education and inflation both matter."]


def test_more_occurrences_rank_higher() -> None:
    r = KeywordRetriever()
    r.index(make_chunks("Tax policy.", "Tax, tax and more tax."))
    assert hit_texts(r.search("tax")) == ["Tax, tax and more tax.", "Tax policy."]


def test_hits_return_the_original_chunk(retriever: KeywordRetriever) -> None:
    """The hit must carry the chunk itself, so its id and offsets lead back to the source."""
    assert retriever.search("inflation")[0].chunk.chunk_id == "d:s1"


def test_no_match_and_k(retriever: KeywordRetriever) -> None:
    assert retriever.search("spaceship") == []
    assert len(retriever.search("education", k=1)) == 1


def test_k_defaults_to_5() -> None:
    r = KeywordRetriever()
    r.index(make_chunks(*[f"Budget line {i}." for i in range(8)]))
    assert len(r.search("budget")) == 5


def test_invalid_input(retriever: KeywordRetriever) -> None:
    with pytest.raises(ValueError):
        retriever.search(" ,, ")
    with pytest.raises(ValueError):
        retriever.search("education", k=0)


def test_invalid_input_raises_query_error(retriever: KeywordRetriever) -> None:
    """A project error (so the CLI prints it nicely) that is still a ValueError."""
    with pytest.raises(QueryError) as caught:
        retriever.search(" ,, ")
    assert isinstance(caught.value, PolicyQAError)
    assert isinstance(caught.value, ValueError)
    with pytest.raises(QueryError):
        retriever.search("education", k=0)


def test_search_before_index() -> None:
    assert KeywordRetriever().search("education") == []


def test_index_replaces_previous_chunks(retriever: KeywordRetriever) -> None:
    retriever.index(make_chunks("Roads and bridges."))
    assert retriever.search("education") == []
    assert hit_texts(retriever.search("roads")) == ["Roads and bridges."]


def test_is_a_retriever() -> None:
    assert isinstance(KeywordRetriever(), Retriever)


def test_searches_the_sample_speech(sample_speech_path: Path) -> None:
    """End to end: clean -> split into sentences -> index -> search."""
    text = clean_text(sample_speech_path.read_text(encoding="utf-8"))
    r = KeywordRetriever()
    r.index(split_sentences(text, "speech"))
    top = r.search("education inflation")[0]
    assert top.chunk.text.startswith("Education and inflation are linked")
    assert top.score == 1.0
    assert text[top.chunk.start_char : top.chunk.end_char] == top.chunk.text
