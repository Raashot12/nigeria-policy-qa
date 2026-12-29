"""Download and check the documents listed in data/corpus/sources.csv.

    uv run python scripts/fetch_corpus.py            # check every document
    uv run python scripts/fetch_corpus.py --record   # also fill in new rows' sha256 and pages

For each row, the document is expected at data/raw/corpus/<doc_id>.<format>. A missing file is
downloaded from its URL. If the site doesn't respond, download it in your browser into that
folder and run the script again: it only checks files that are already there.

A PDF must have text on at least half of its pages (scanned documents are refused, design
§6.1), and its checksum and page count must match what sources.csv records. The script prints
one line per document and exits with code 1 if anything is wrong.
"""

import argparse
import csv
import hashlib
import sys
import urllib.request
from pathlib import Path

from pypdf import PdfReader

from policy_qa.config import get_settings
from policy_qa.core.exceptions import PolicyQAError
from policy_qa.ingest.corpus import SOURCE_COLUMNS, SourceEntry, load_sources

FLOOR_DOCUMENTS = 4  # design §6.1: below this, stop and ask the owner
FLOOR_PAGES = 100
USER_AGENT = "policy-qa corpus fetcher (learning project)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--record", action="store_true", help="fill in new rows' sha256/pages")
    args = parser.parse_args()

    settings = get_settings()
    sources_path = settings.corpus_dir / "sources.csv"
    raw_dir = settings.raw_corpus_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        entries = load_sources(sources_path, require_checksums=not args.record)
    except PolicyQAError as error:
        print(f"Error: {error}")
        return 1

    problems = 0
    recorded: dict[str, tuple[str, int]] = {}
    total_pages = 0
    for entry in entries:
        path = raw_dir / entry.filename
        if not path.exists() and not _download(entry, path):
            print(f"MISSING {entry.doc_id}: download {entry.url} into {path}")
            problems += 1
            continue

        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            pages, pages_with_text = _count_pages(path, entry)
        except Exception as error:  # a damaged file: report it and carry on with the rest
            print(f"FAIL    {entry.doc_id}: could not read {path.name} ({error})")
            problems += 1
            continue

        if entry.format == "pdf" and pages_with_text * 2 < pages:
            print(
                f"FAIL    {entry.doc_id}: text on only {pages_with_text} of {pages} pages"
                " (scanned?)"
            )
            problems += 1
            continue
        if not entry.sha256:
            recorded[entry.doc_id] = (checksum, pages)
            print(f"RECORD  {entry.doc_id}: {_pages(pages)}, sha256 {checksum[:12]}...")
        elif checksum != entry.sha256:
            print(f"FAIL    {entry.doc_id}: the file has changed (sha256 does not match)")
            problems += 1
            continue
        elif pages != entry.pages:
            print(f"FAIL    {entry.doc_id}: {pages} pages, but sources.csv says {entry.pages}")
            problems += 1
            continue
        else:
            print(f"OK      {entry.doc_id}: {_pages(pages)}")
        total_pages += pages

    if recorded:
        _write_recorded(sources_path, recorded)

    print(f"\n{len(entries)} documents listed, {total_pages} pages checked, {problems} problem(s).")
    if len(entries) < FLOOR_DOCUMENTS or total_pages < FLOOR_PAGES:
        print(
            f"Below the floor of {FLOOR_DOCUMENTS} documents and about {FLOOR_PAGES} pages "
            "(design section 6.1): stop and ask the owner before going on."
        )
    return 1 if problems else 0


def _pages(n: int) -> str:
    return "1 page" if n == 1 else f"{n} pages"


def _download(entry: SourceEntry, path: Path) -> bool:
    if not entry.url:
        return False
    request = urllib.request.Request(entry.url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
    except OSError as error:
        print(f"        {entry.doc_id}: download failed ({error})")
        return False
    path.write_bytes(data)
    print(f"        {entry.doc_id}: downloaded {len(data):,} bytes")
    return True


def _count_pages(path: Path, entry: SourceEntry) -> tuple[int, int]:
    """Return (pages, pages with any text). A web page counts as one page with text."""
    if entry.format == "html":
        return 1, 1
    reader = PdfReader(path)
    with_text = sum(1 for page in reader.pages if (page.extract_text() or "").strip())
    return len(reader.pages), with_text


def _write_recorded(path: Path, recorded: dict[str, tuple[str, int]]) -> None:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row["doc_id"] in recorded:
            row["sha256"], pages = recorded[row["doc_id"]]
            row["pages"] = str(pages)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(SOURCE_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Recorded {len(recorded)} new checksum(s) in {path}")


if __name__ == "__main__":
    sys.exit(main())
