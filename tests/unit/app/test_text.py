"""Answers and sources as the page shows them."""

import re

import pytest

from policy_qa.app.text import source_line, to_markdown
from policy_qa.core.models import Citation

TITLES = {"plan": "2026-2028 MTEF and FSP", "speech": "2026 Budget Speech"}
FORMATS = {"plan": "pdf", "speech": "html"}
URLS = {"plan": "https://example.gov.ng/plan/download", "speech": "https://example.gov.ng/speech/"}


def test_dollar_signs_are_not_maths() -> None:
    """Streamlit draws the text between two dollar signs as a formula (Review Focus 1)."""
    assert to_markdown("US$75 and US$64.90") == r"US\$75 and US\$64.90"


@pytest.mark.parametrize("text", ["![x](http://a.example)", "[click](http://a.example)", ":red[x]"])
def test_links_and_images_are_escaped(text: str) -> None:
    assert not re.search(r"(?<!\\)[\[\]]", to_markdown(text))


def test_other_symbols_show_as_written() -> None:
    assert to_markdown("a < b ~5% `x`") == r"a \< b \~5% \`x\`"
    assert to_markdown(r"back\slash") == r"back\\slash"


def test_bold_and_lists_still_work() -> None:
    assert to_markdown("- **Deficit:** 3.61%") == "- **Deficit:** 3.61%"


def test_source_line_pdf() -> None:
    """The Budget Office's links download the file, so the reader is told which page to turn to."""
    assert source_line(Citation(2, "plan", 32, "..."), TITLES, FORMATS, URLS) == (
        "[2] 2026-2028 MTEF and FSP, page 32",
        "Download the PDF, then go to page 32",
        "https://example.gov.ng/plan/download",
    )


def test_source_line_web_page() -> None:
    assert source_line(Citation(1, "speech", 1, "..."), TITLES, FORMATS, URLS) == (
        "[1] 2026 Budget Speech, web page",
        "Open the web page",
        "https://example.gov.ng/speech/",
    )
