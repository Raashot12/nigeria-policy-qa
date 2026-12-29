"""Load text PDFs into ``Document`` objects, one ``Page`` per PDF page."""

from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from policy_qa.core.exceptions import DocumentLoadError
from policy_qa.core.models import Document, Page


class PdfLoader:
    """Reads a text PDF and returns it as a ``Document`` that keeps every page and its number.

    Page numbers are PDF page numbers: 1 is the first page of the file, which is what a PDF
    viewer shows, not the number printed on the paper. Search results cite these numbers, so a
    blank page must still be kept: otherwise every page after it would get the wrong number.
    """

    def load(self, path: Path) -> Document:
        """Read ``path`` and return a ``Document``.

        - ``doc_id`` is the file name without its extension (``path.stem``).
        - ``source`` is ``str(path)``.
        - ``pages`` holds one ``Page`` per PDF page, numbered from 1, with the text exactly as
          ``page.extract_text()`` gives it (no cleaning; ``None`` counts as ``""``). Blank pages
          are kept.
        - ``text`` is the page texts joined with a blank line: ``"\\n\\n".join(...)``.

        Raises ``DocumentLoadError`` when:
        - the file doesn't exist ("File not found: ...");
        - it isn't a PDF pypdf can read ("could not read ...");
        - it is password-protected ("... is encrypted");
        - fewer than half of its pages have any non-space text
          ("... has no extractable text (scanned?)").
        """
        if not path.is_file():
            raise DocumentLoadError(f"File not found: {path}")

        try:
            reader = PdfReader(path)
            if reader.is_encrypted:
                raise DocumentLoadError(f"{path.name} is encrypted")
            texts = [page.extract_text() or "" for page in reader.pages]
        except PdfReadError as error:
            raise DocumentLoadError(f"could not read {path.name} ({error})") from None

        pages_with_text = sum(1 for text in texts if text.strip())
        if pages_with_text * 2 < len(texts):
            raise DocumentLoadError(f"{path.name} has no extractable text (scanned?)")

        pages = tuple(Page(number, text) for number, text in enumerate(texts, start=1))
        return Document(
            doc_id=path.stem,
            source=str(path),
            text="\n\n".join(texts),
            pages=pages,
        )
