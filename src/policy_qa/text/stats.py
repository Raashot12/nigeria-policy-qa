"""Word statistics: split text into words, count them, and find the most frequent ones."""

import re
from collections import Counter

# Very common words that carry little meaning on their own ("the", "and", ...).
# Removing them makes word counts show what a document is actually ABOUT.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "she",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "will",
        "with",
        "you",
        "your",
    }
)

# A word: letters/digits, optionally joined by ' . or - BETWEEN letters/digits.
TOKEN = re.compile(r"[a-z0-9]+(?:['.\-][a-z0-9]+)*")

# Word processors turn ' into ‘ or ’. Map both back to ' so "Nigeria’s" == "Nigeria's".
CURLY_TO_STRAIGHT = str.maketrans({"\u2018": "'", "\u2019": "'"})


def tokenize(text: str) -> list[str]:
    """Split ``text`` into lowercase words ("tokens"), dropping punctuation.

    A token is letters and digits, optionally joined by an apostrophe, full stop or hyphen
    that sits BETWEEN two letters/digits: ``"education's"``, ``"n3.5"``, ``"state-owned"``.
    Curly apostrophes (as Word types them) count as straight ones: ``Nigeria’s`` is ``nigeria's``.
    """
    text = text.translate(CURLY_TO_STRAIGHT)
    return TOKEN.findall(text.lower())


def count_words(text: str) -> int:
    """Return the number of tokens in ``text``."""
    return len(tokenize(text))


def word_frequencies(
    text: str, *, remove_stopwords: bool = True, top_n: int | None = None
) -> list[tuple[str, int]]:
    """Return ``(word, count)`` pairs, most frequent first.

    - Ties are broken alphabetically: ``("budget", 2)`` comes before ``("the", 2)``.
    - ``remove_stopwords=True`` (the default) leaves out every word in ``STOPWORDS``.
    - ``top_n`` keeps only the first ``top_n`` pairs; ``None`` keeps them all.
    """
    words = tokenize(text)
    if remove_stopwords:
        words = [word for word in words if word not in STOPWORDS]

    counts = Counter(words)

    # Most frequent first; ties broken alphabetically.
    pairs = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))

    if top_n is not None:
        pairs = pairs[:top_n]
    return pairs
