"""Turn answers and citations into text the page can show safely and exactly."""

import re
from collections.abc import Mapping

from policy_qa.core.models import Citation

# Symbols Markdown would act on: "$" starts a formula, "[" a link or image, "~" a strike-through.
SPECIAL = re.compile(r"[\\$\[\]<~`]")


def to_markdown(text: str) -> str:
    """Escape ``text`` so it shows as written. Bold and lists keep working; links and images don't,
    so an answer can never send a visitor to another website."""
    return SPECIAL.sub(lambda match: "\\" + match.group(), text)


def source_line(
    citation: Citation,
    titles: Mapping[str, str],
    formats: Mapping[str, str],
    urls: Mapping[str, str],
) -> tuple[str, str, str]:
    """A source's label, its link's words, and the link.

    The Budget Office's links download the PDF, so they can't open at a page: the words say which
    page to turn to.
    """
    doc_id = citation.doc_id
    if formats[doc_id] == "html":
        where, link = "web page", "Open the web page"
    else:
        where = f"page {citation.page}"
        link = f"Download the PDF, then go to {where}"
    return f"[{citation.number}] {titles[doc_id]}, {where}", link, urls[doc_id]
