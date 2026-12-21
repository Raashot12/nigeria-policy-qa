"""Load plain-text (.txt) files into ``Document`` objects."""

from pathlib import Path

from policy_qa.core.exceptions import DocumentLoadError
from policy_qa.core.models import Document, Page


class TextLoader:
    """Reads a .txt file and returns it as a single-page ``Document``.

    Real-world files are messy, so this loader must cope with:
    - a UTF-8 "BOM" (an invisible marker Notepad adds at the start of some files),
    - Windows "cp1252" encoding (files saved from Word, with curly quotes),
    - missing files and empty files, which raise ``DocumentLoadError`` with a clear message.
    """

    def load(self, path: Path) -> Document:
        """Read ``path`` and return a ``Document``.

        - ``doc_id`` is the file name without its extension (``path.stem``).
        - ``source`` is ``str(path)``.
        - ``text`` is the file's text, unchanged apart from decoding.
        - ``pages`` is a tuple holding one ``Page`` (number 1) with the same text.

        Decoding: UTF-16 if the file starts with a UTF-16 BOM, else UTF-8, else cp1252.

        Raises:
            DocumentLoadError: if the file does not exist, cannot be decoded, or contains
                only whitespace.
        """
        if not path.is_file():
            raise DocumentLoadError(f"File not found: {path}")
        text = _decode(path.read_bytes(), path)
        if not text.strip():
            raise DocumentLoadError(f"File is empty: {path}")
        page = Page(number=1, text=text)
        return Document(
            doc_id=path.stem,
            source=str(path),
            text=text,
            pages=(page,),
        )


def _decode(raw: bytes, path: Path) -> str:
    """Turn the file's bytes into text, trying the encodings real documents use."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings: tuple[str, ...] = ("utf-16",)  # the BOM says which byte order
    else:
        encodings = ("utf-8-sig", "cp1252")
    for encoding in encodings:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentLoadError(f"Cannot decode {path}: it is not UTF-8, UTF-16 or cp1252 text")
