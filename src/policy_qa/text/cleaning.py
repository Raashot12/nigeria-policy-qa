"""Clean raw document text so it is ready for splitting and searching."""

import re
from collections import Counter

from policy_qa.core.models import Document, Page

# A non-blank line that appears this many times or more is a running header or footer
# (for example "Source: ... Page 1 of 6" printed on every page of a PDF), not content.
REPEATED_LINE_THRESHOLD = 3

# Across a whole document (clean_pages), a line is a running header or footer when it is on at
# least this many pages AND on at least this share of all the pages.
HEADER_MIN_PAGES = 3
HEADER_MIN_SHARE = 0.5


def clean_text(text: str) -> str:
    """Return ``text`` with layout noise removed, keeping its case and punctuation.

    Lowercasing is NOT done here (it happens later, in ``tokenize``), so cleaned text
    still reads nicely when we show it to a user.

    Apply these rules in this order:

    1. Turn Windows (``\\r\\n``) and old Mac (``\\r``) line endings into ``\\n``. Form feeds
       (``\\f``, the page break ``pdftotext`` writes) are KEPT for now: rule 7 needs them.
    2. Join a word hyphenated across a line break, but only when the next line starts with
       a lowercase letter: ``"infra-\\nstructure"`` becomes ``"infrastructure"``, while
       ``"2025-\\nBudget"`` stays as it is.
    3. Remove lines that hold only a page number, optionally preceded by ``Page`` and
       followed by ``of N`` (``"   2   "``, ``"Page 3"``, ``"Page 2 of 6"``), ignoring case.
       Remove the whole line, newline included (but keep a form feed at its start).
    4. Remove running headers and footers: every non-blank line that appears
       ``REPEATED_LINE_THRESHOLD`` times or more (again keeping a form feed at its start).
    5. Collapse runs of spaces and tabs into a single space.
    6. Strip spaces and tabs from the start and end of each line.
    7. Rejoin a sentence that a page break split: across a form feed, when the text before
       ends in a lowercase letter, comma or semicolon and the text after starts lowercase
       (``"barring\\n\\n\\fmajor supply shocks"`` becomes ``"barring major supply shocks"``).
    8. Turn the remaining form feeds into ``\\n``.
    9. Collapse 3 or more newlines in a row into exactly 2 (one blank line).
    10. Strip the whole text.
    """
    # Rule 1: turn Windows (\r\n) and old Mac (\r) line endings into \n.
    text = re.sub(r"\r\n?", "\n", text)
    # Rule 2: join a word split across a line break, if the next line starts lowercase.
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    # Rule 3: remove page-number lines ("   2   ", "Page 3", "Page 2 of 6"), any case.
    text = re.sub(
        r"^(\f?)[ \t]*(?:page[ \t]+)?\d+(?:[ \t]+of[ \t]+\d+)?[ \t]*(?:\n|$)",
        r"\1",
        text,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    # Rule 4: remove running headers and footers (non-blank lines repeated 3+ times).
    text = _remove_repeated_lines(text)

    # Rule 5: collapse runs of spaces and tabs into a single space.
    text = re.sub(r"[ \t]+", " ", text)

    # Rule 6: strip spaces and tabs (not form feeds) from both ends of each line.
    text = "\n".join(line.strip(" \t") for line in text.split("\n"))

    # Rule 7: rejoin a sentence split by a page break ("barring\n\n\fmajor supply shocks").
    text = re.sub(r"([a-z,;])[\n\f]*\f[\n\f]*(?=[a-z])", r"\1 ", text)

    # Rule 8: the remaining form feeds are ordinary line breaks.
    text = text.replace("\f", "\n")

    # Rule 9: collapse 3 or more newlines into exactly 2 (one blank line).
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Rule 10: strip the whole text.
    return text.strip()


def _remove_repeated_lines(text: str) -> str:
    """Drop every non-blank line that appears ``REPEATED_LINE_THRESHOLD`` times or more.

    A form feed at the start of a dropped line is kept, so the page break is not lost.
    """
    lines = text.split("\n")
    counts = Counter(line.strip() for line in lines)
    kept = []
    for line in lines:
        if line.strip() and counts[line.strip()] >= REPEATED_LINE_THRESHOLD:
            if line.startswith("\f"):
                kept.append("\f")
            continue
        kept.append(line)
    return "\n".join(kept)


def clean_pages(document: Document) -> Document:
    """Return a cleaned copy of ``document``, page by page, keeping every page and its number.

    Do these steps in this order:

    1. Find the running headers and footers: a line (compared after ``.strip()``, and never a
       blank line) that appears on at least ``HEADER_MIN_PAGES`` pages AND on at least
       ``HEADER_MIN_SHARE`` (half) of all the pages. Count each line at most once per page.
    2. Remove those lines from every page.
    3. Run ``clean_text`` on what is left of each page.
    4. Return a new ``Document`` with the same ``doc_id``, ``source`` and ``metadata``, the
       cleaned pages (same numbers, same order, blank pages kept as ``""``), and
       ``text = "\n\n".join(the cleaned page texts)``.

    The input ``document`` is not changed.
    """
    counts: Counter[str] = Counter()
    for page in document.pages:
        lines_on_page = {line.strip() for line in page.text.split("\n") if line.strip()}
        counts.update(lines_on_page)

    total_pages = len(document.pages)
    headers = {
        line
        for line, pages_with_line in counts.items()
        if pages_with_line >= HEADER_MIN_PAGES and pages_with_line >= HEADER_MIN_SHARE * total_pages
    }

    cleaned_pages = []
    for page in document.pages:
        kept_lines = [line for line in page.text.split("\n") if line.strip() not in headers]
        cleaned_text = clean_text("\n".join(kept_lines))
        cleaned_pages.append(Page(page.number, cleaned_text))

    return Document(
        doc_id=document.doc_id,
        source=document.source,
        text="\n\n".join(page.text for page in cleaned_pages),
        pages=tuple(cleaned_pages),
        metadata=document.metadata,
    )
