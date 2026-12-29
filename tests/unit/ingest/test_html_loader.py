"""Tests for HtmlLoader: an official web page saved as .html becomes a one-page Document."""

from pathlib import Path

import pytest

from policy_qa.core.exceptions import DocumentLoadError
from policy_qa.core.interfaces import Loader
from policy_qa.core.models import Page
from policy_qa.ingest.html_loader import HtmlLoader


def write(tmp_path: Path, html: str) -> Path:
    p = tmp_path / "page.html"
    p.write_text(html, encoding="utf-8")
    return p


def test_html_keeps_main_text_in_order(sample_html_path: Path) -> None:
    doc = HtmlLoader().load(sample_html_path)
    assert doc.text.split("\n\n") == [
        "2026 Budget Speech",
        "The budget sets aside \u20a63.5 trillion for \u201ccritical\u201d infrastructure \u2013 "
        "roads and rail.",
        "Security spending rises to protect farmers.",
    ]


@pytest.mark.parametrize("clutter", ["Home", "var x", "Copyright", "Latest News", "Kano", "color"])
def test_html_drops_menus_scripts_footers_and_sidebars(
    sample_html_path: Path, clutter: str
) -> None:
    assert clutter not in HtmlLoader().load(sample_html_path).text


def test_html_is_one_page(sample_html_path: Path) -> None:
    doc = HtmlLoader().load(sample_html_path)
    assert doc.doc_id == "sample_speech"
    assert doc.source == str(sample_html_path)
    assert doc.pages == (Page(1, doc.text),)


def test_is_a_loader() -> None:
    assert isinstance(HtmlLoader(), Loader)


@pytest.mark.parametrize(
    "cls",
    [
        "sidebar",
        "related-posts",
        "widget-area",
        "share-buttons",
        "js-tools",
        "font-size-button",
        "timezone-card",
    ],
)
def test_skips_clutter_by_class_name(tmp_path: Path, cls: str) -> None:
    doc = HtmlLoader().load(
        write(tmp_path, f'<p>Main.</p><div class="x {cls}"><p>Noise.</p></div>')
    )
    assert doc.text == "Main."


def test_line_breaks_and_unclosed_tags(tmp_path: Path) -> None:
    doc = HtmlLoader().load(write(tmp_path, "<p>One<br>two</p><img src='x.png'><p>Three"))
    assert doc.text == "One two\n\nThree"


def test_entities_are_decoded(tmp_path: Path) -> None:
    assert HtmlLoader().load(write(tmp_path, "<p>Roads &amp; rail &#8358;5bn</p>")).text == (
        "Roads & rail \u20a65bn"
    )


def test_cp1252_page(tmp_path: Path) -> None:
    p = tmp_path / "old.html"
    p.write_bytes("<p>Nigeria\u2019s budget</p>".encode("cp1252"))
    assert HtmlLoader().load(p).text == "Nigeria\u2019s budget"


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DocumentLoadError, match="not found"):
        HtmlLoader().load(tmp_path / "nope.html")


def test_page_without_text(tmp_path: Path) -> None:
    with pytest.raises(DocumentLoadError, match="no text"):
        HtmlLoader().load(write(tmp_path, "<nav><p>Home</p></nav><script>x()</script>"))
