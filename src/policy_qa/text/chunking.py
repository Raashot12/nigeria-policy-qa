"""Cut a cleaned document into passages ("chunks") that search can return.

Stage 1 searched single sentences. A passage of several sentences gives search more context to
match on, and the overlap (repeating the last sentence of one passage at the start of the next)
means an idea that spans two passages is still found whole in one of them.
"""

from policy_qa.core.models import Chunk, Document
from policy_qa.text.sentences import split_sentences


def chunk_document(
    document: Document, *, max_words: int = 150, overlap_sentences: int = 1
) -> list[Chunk]:
    """Return the passages of ``document``, page by page, in order.

    ``document`` is a cleaned document (``clean_pages``): its ``text`` is its page texts joined
    by ``"\\n\\n"``, so page 1 starts at offset 0 and every later page starts
    ``len(previous page's text) + 2`` characters after the previous one.

    For each page, in order:
    1. Split the page's text into sentences with ``split_sentences(page.text, doc_id)``.
    2. Group consecutive sentences, starting at sentence ``start``, while the group's word count
       (``len(text.split())``) stays at most ``max_words``. A group always holds at least one
       sentence, so a sentence longer than ``max_words`` is a chunk on its own.
    3. When a group ends before the page's last sentence, the next group starts at
       ``max(group_end - overlap_sentences, group_start + 1)``: it repeats the last
       ``overlap_sentences`` sentences, but always moves at least one sentence forward.
       (``group_end`` is the index just after the group's last sentence.)
    4. Each group becomes a ``Chunk``:
       - ``chunk_id = f"{doc_id}:p{page_number}:c{n}"``, where ``n`` counts from 0 on each page;
       - ``doc_id`` is the document's, ``page`` is the page's number;
       - ``start_char``/``end_char`` point into ``document.text`` (from the start of the group's
         first sentence to the end of its last), and ``text`` is that slice of ``document.text``.

    A page with no sentences (blank) gives no chunks. Raises ``ValueError`` if ``max_words < 1``
    or ``overlap_sentences < 0``.
    """
    if max_words < 1:
        raise ValueError(f"max_words must be at least 1, got {max_words}")
    if overlap_sentences < 0:
        raise ValueError(f"overlap_sentences can't be negative, got {overlap_sentences}")

    chunks: list[Chunk] = []
    page_start = 0  # where the current page begins in document.text
    for page in document.pages:
        sentences = split_sentences(page.text, document.doc_id)
        start = 0  # the first sentence of the next chunk
        number = 0  # counts the chunks on this page: c0, c1, ...
        while start < len(sentences):
            # Grow the group one sentence at a time while it fits in max_words.
            end = start + 1
            words = len(sentences[start].text.split())
            while end < len(sentences) and words + len(sentences[end].text.split()) <= max_words:
                words += len(sentences[end].text.split())
                end += 1

            # The chunk runs from the first sentence's start to the last sentence's end.
            first_char = page_start + sentences[start].start_char
            last_char = page_start + sentences[end - 1].end_char
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}:p{page.number}:c{number}",
                    doc_id=document.doc_id,
                    text=document.text[first_char:last_char],
                    start_char=first_char,
                    end_char=last_char,
                    page=page.number,
                )
            )
            number += 1

            if end >= len(sentences):
                break  # that was the page's last sentence
            start = max(end - overlap_sentences, start + 1)  # overlap, but always move forward
        page_start += len(page.text) + 2  # + 2 for the "\n\n" between pages

    return chunks
