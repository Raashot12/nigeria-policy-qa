"""Spec tests for split_sentences. Together, these tests define what "correct" means for Task 5."""

from pathlib import Path

from policy_qa.core.models import Chunk
from policy_qa.text.cleaning import clean_text
from policy_qa.text.sentences import ABBREVIATIONS, split_sentences


def texts(chunks: list[Chunk]) -> list[str]:
    return [c.text for c in chunks]


def test_basic_split() -> None:
    assert texts(split_sentences("First one. Second one! Third?", "d")) == [
        "First one.",
        "Second one!",
        "Third?",
    ]


def test_ids_and_doc_id() -> None:
    chunks = split_sentences("A b. C d.", "speech")
    assert [c.chunk_id for c in chunks] == ["speech:s0", "speech:s1"]
    assert {c.doc_id for c in chunks} == {"speech"}


def test_offsets_point_back_into_the_text() -> None:
    """Every chunk must say exactly where in the original text it came from."""
    text = "  Hon. Speaker, I thank you.  Dr. Okafor agrees.\n\nNext."
    chunks = split_sentences(text, "d")
    assert len(chunks) == 3
    for c in chunks:
        assert text[c.start_char : c.end_char] == c.text


def test_chunks_have_no_surrounding_whitespace() -> None:
    for c in split_sentences("  One.   Two.  \n\n  Three.  ", "d"):
        assert c.text == c.text.strip()


def test_abbreviations_do_not_end_sentences() -> None:
    assert texts(split_sentences("Hon. Speaker, I thank you. Dr. Okafor agrees.", "d")) == [
        "Hon. Speaker, I thank you.",
        "Dr. Okafor agrees.",
    ]


def test_abbreviations_ignore_case_and_allow_inner_dots() -> None:
    text = "MR. Bello spoke, e.g. about roads. Then we voted."
    assert texts(split_sentences(text, "d")) == [
        "MR. Bello spoke, e.g. about roads.",
        "Then we voted.",
    ]


def test_abbreviation_list_has_the_required_words() -> None:
    assert {"mr", "mrs", "ms", "dr", "hon", "no", "vs", "etc", "e.g", "i.e"} <= ABBREVIATIONS


def test_decimals_do_not_end_sentences() -> None:
    assert texts(split_sentences("We allocate N3.5 trillion. Education gets more.", "d")) == [
        "We allocate N3.5 trillion.",
        "Education gets more.",
    ]


def test_blank_line_ends_a_sentence() -> None:
    assert texts(split_sentences("Budget Highlights\n\nWe will invest.", "d")) == [
        "Budget Highlights",
        "We will invest.",
    ]


def test_single_newline_does_not_split() -> None:
    assert texts(split_sentences("We will\ninvest more.", "d")) == ["We will\ninvest more."]


def test_last_sentence_without_full_stop_is_kept() -> None:
    assert texts(split_sentences("One. And then", "d")) == ["One.", "And then"]


def test_empty_text() -> None:
    assert split_sentences("", "d") == []
    assert split_sentences("  \n ", "d") == []


def test_splits_the_cleaned_sample_speech(sample_speech_path: Path) -> None:
    text = clean_text(sample_speech_path.read_text(encoding="utf-8"))
    sentences = texts(split_sentences(text, "speech"))
    assert len(sentences) == 7
    assert sentences[0] == "BUDGET SPEECH 2026"
    assert sentences[1].startswith("Hon. Speaker")
    assert sentences[2] == "Our total budget is N3.5 trillion."
    assert sentences[-1].startswith("Education and inflation are linked")
