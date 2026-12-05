"""Clean raw document text so it is ready for splitting and searching.

YOUR TASK (Stage 1, Task 4): implement ``clean_text`` until every test in
``tests/unit/text/test_cleaning.py`` passes. Run them with:

    uv run pytest tests/unit/text -v
"""


def clean_text(text: str) -> str:
    """Return ``text`` with layout noise removed, keeping its case and punctuation.

    Lowercasing is NOT done here (it happens later, in ``tokenize``), so cleaned text
    still reads nicely when we show it to a user.

    Apply these rules in this order:

    1. Turn Windows (``\\r\\n``) and old Mac (``\\r``) line endings into ``\\n``.
    2. Join a word hyphenated across a line break, but only when the next line starts with
       a lowercase letter: ``"infra-\\nstructure"`` becomes ``"infrastructure"``, while
       ``"2025-\\nBudget"`` stays as it is.
    3. Remove lines that hold only a page number, optionally preceded by ``Page``
       (``"   2   "``, ``"Page 3"``), ignoring case. Remove the whole line, newline included.
    4. Collapse runs of spaces and tabs into a single space.
    5. Strip spaces from the start and end of each line.
    6. Collapse 3 or more newlines in a row into exactly 2 (one blank line).
    7. Strip the whole text.

    Hint: use the ``re`` module (add ``import re`` at the top of the file). Write one small
    step per rule, each with a comment, and reassign ``text`` as you go.
    """
    raise NotImplementedError("Task 4: implement clean_text")
