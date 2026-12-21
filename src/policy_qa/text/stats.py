"""Word statistics: split text into words, count them, and find the most frequent ones.

YOUR TASK (Stage 1, Task 6): implement everything below until every test in
``tests/unit/text/test_stats.py`` passes. Run them with:

    uv run pytest tests/unit/text/test_stats.py -v
"""

# Very common words that carry little meaning on their own ("the", "and", ...).
# Removing them makes word counts show what a document is actually ABOUT.
# YOUR TASK: fill this in. It must contain at least: the, and, of, a, to, in.
STOPWORDS: frozenset[str] = frozenset()


def tokenize(text: str) -> list[str]:
    """Split ``text`` into lowercase words ("tokens"), dropping punctuation.

    A token is letters and digits, optionally joined by an apostrophe, full stop or hyphen
    that sits BETWEEN two letters/digits: ``"education's"``, ``"n3.5"``, ``"state-owned"``.
    Use this pattern: ``r"[a-z0-9]+(?:['.\\-][a-z0-9]+)*"`` on the lowercased text.
    """
    raise NotImplementedError("Task 6: implement tokenize")


def count_words(text: str) -> int:
    """Return the number of tokens in ``text``."""
    raise NotImplementedError("Task 6: implement count_words")


def word_frequencies(
    text: str, *, remove_stopwords: bool = True, top_n: int | None = None
) -> list[tuple[str, int]]:
    """Return ``(word, count)`` pairs, most frequent first.

    - Ties are broken alphabetically: ``("budget", 2)`` comes before ``("the", 2)``.
    - ``remove_stopwords=True`` (the default) leaves out every word in ``STOPWORDS``.
    - ``top_n`` keeps only the first ``top_n`` pairs; ``None`` keeps them all.
    """
    raise NotImplementedError("Task 6: implement word_frequencies")
