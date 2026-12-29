"""Load an official web page, saved as .html, into a one-page ``Document``.

Some official texts (for example State House budget speeches) are published only as web pages.
A page holds much more than the speech: menus, scripts, sidebars of "latest news", a footer. The
loader keeps only the readable blocks (headings, paragraphs, list items, quotes) and skips
everything inside clutter: by tag (``nav``, ``header``, ``footer``, ``aside``, ``script``,
``style``) or by a class name that marks it (``sidebar``, ``related``, ``widget``, ``tools``, ...).
The class list comes from the State House pages in the library: their sidebars, text-size
buttons and time-zone cards are plain ``div``s with those class names.
"""

import re
from html.parser import HTMLParser
from pathlib import Path

from policy_qa.core.exceptions import DocumentLoadError
from policy_qa.core.models import Document, Page

BLOCK_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote"}
SKIP_TAGS = {"script", "style", "nav", "header", "footer", "aside", "noscript", "form"}
SKIP_CLASS = re.compile(
    r"sidebar|related|widget|share|comment|breadcrumb|menu|tools|font-size|translate|timezone",
    re.IGNORECASE,
)
# Tags that never have a closing tag, so they never go on the stack of open elements.
VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "source",
    "wbr",
}


class HtmlLoader:
    """Reads a saved web page and returns its main text as a single-page ``Document``."""

    def load(self, path: Path) -> Document:
        """Read ``path`` and return a ``Document`` with one ``Page`` (number 1).

        ``text`` is the page's readable blocks, in order, each with its spaces tidied, joined by
        a blank line. Decoding: UTF-8 (with or without BOM), else cp1252. Raises
        ``DocumentLoadError`` if the file doesn't exist or has no text outside the clutter.
        """
        if not path.is_file():
            raise DocumentLoadError(f"File not found: {path}")
        raw = path.read_bytes()
        try:
            html = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            html = raw.decode("cp1252", errors="replace")

        parser = _BlockParser()
        parser.feed(html)
        parser.close()
        text = "\n\n".join(parser.blocks)
        if not text:
            raise DocumentLoadError(f"{path.name} has no text outside menus, scripts and sidebars")
        return Document(doc_id=path.stem, source=str(path), text=text, pages=(Page(1, text),))


class _BlockParser(HTMLParser):
    """Collects the text of readable blocks that aren't inside clutter."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)  # turns &amp; and &#8358; into & and ₦
        self.blocks: list[str] = []
        self._open: list[tuple[str, bool]] = []  # (tag, is clutter) for every open element
        self._buffer: list[str] | None = None  # text of the block being read, if any

    def _in_clutter(self) -> bool:
        return any(skip for _, skip in self._open)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "br":
            if self._buffer is not None:
                self._buffer.append(" ")
            return
        if tag in VOID_TAGS:
            return
        if tag in BLOCK_TAGS:
            self._flush()  # a new block ends the previous one (for example an unclosed <p>)
        classes = dict(attrs).get("class") or ""
        self._open.append((tag, tag in SKIP_TAGS or bool(SKIP_CLASS.search(classes))))
        if tag in BLOCK_TAGS and not self._in_clutter():
            self._buffer = []

    def handle_endtag(self, tag: str) -> None:
        if tag in BLOCK_TAGS:
            self._flush()
        if any(open_tag == tag for open_tag, _ in self._open):
            while self._open and self._open.pop()[0] != tag:
                pass  # close any elements left open inside this one

    def handle_data(self, data: str) -> None:
        if self._buffer is not None and not self._in_clutter():
            self._buffer.append(data)

    def close(self) -> None:
        super().close()
        self._flush()  # a block still open at the end of the file

    def _flush(self) -> None:
        if self._buffer is not None:
            text = " ".join("".join(self._buffer).split())
            if text:
                self.blocks.append(text)
        self._buffer = None
