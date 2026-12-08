"""Clean raw document text so it is ready for splitting and searching."""

import re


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
    """
    # Rule 1: turn Windows (\r\n) and old Mac (\r) line endings into \n.
    text = re.sub(r"\r\n?", "\n", text)
    # Rule 2: join a word split across a line break, if the next line starts lowercase.
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    # Rule 3: remove lines that hold only a page number ("   2   ", "Page 3"), any case.
    text = re.sub(
        r"^[ \t]*(?:page[ \t]+)?\d+[ \t]*(?:\n|$)",
        "",
        text,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    # Rule 4: collapse runs of spaces and tabs into a single space.
    text = re.sub(r"[ \t]+", " ", text)

    # Rule 5: strip spaces from the start and end of each line.
    text = "\n".join(line.strip() for line in text.split("\n"))

    # Rule 6: collapse 3 or more newlines into exactly 2 (one blank line).
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Rule 7: strip the whole text.
    return text.strip()
