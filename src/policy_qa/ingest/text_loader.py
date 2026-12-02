"""Load plain-text (.txt) files into ``Document`` objects.

YOUR TASK (Stage 1, Task 3): implement ``TextLoader.load`` until every test in
``tests/unit/ingest/test_text_loader.py`` passes. Run them with:

    uv run pytest tests/unit/ingest -v
"""

from pathlib import Path

from policy_qa.core.exceptions import DocumentLoadError  # noqa: F401  (you will need it)
from policy_qa.core.models import Document, Page  # noqa: F401  (you will need Page)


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

        Hint: try ``encoding="utf-8-sig"`` first (it also removes a BOM). If that raises
        ``UnicodeDecodeError``, try again with ``encoding="cp1252"``.
        """
        raise NotImplementedError("Task 3: implement TextLoader.load")
