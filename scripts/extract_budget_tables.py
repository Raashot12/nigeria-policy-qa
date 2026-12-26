"""Build data/curated/fg_budget_by_ministry_2024_2026.csv from the Appropriation Act PDFs.

A one-off data-preparation script (design §6.4). It is NOT part of the ``policy_qa`` package.

Each ministry's section of an Appropriation Act starts with a summary table: one line per
agency, with PERSONNEL, OVERHEAD, CAPITAL and TOTAL ALLOCATION columns, a printed total line, and
sometimes a ministry-level line above the agencies. This script reads those tables **by position**
(which column a number sits under), because plain text extraction scrambles the column order.

Checks, all with a tolerance of 1,000,000 naira (design §6.2):
- every line it uses must satisfy personnel + overhead + capital == total;
- the ministry line (when printed) must equal the printed total line;
- the agency lines must add up to the printed total line.
Any failure is reported and the script exits with code 1, unless the owner has ruled on it
(see ``RESOLUTIONS``). Nothing is adjusted silently.

2024 cannot be read this way: the 2024 Act is a scanned image. Its ministry lines were transcribed
by eye into ``scripts/transcribed_2024.csv`` and are checked with the same arithmetic.

Usage (from the repository root, with the PDFs in data/raw/sources/):

    uv run python scripts/extract_budget_tables.py
"""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data" / "raw" / "sources"
OUTPUT = ROOT / "data" / "curated" / "fg_budget_by_ministry_2024_2026.csv"
TRANSCRIBED_2024 = Path(__file__).with_name("transcribed_2024.csv")
TOLERANCE = 1_000_000  # naira

PDFS = {
    2025: SOURCES / "appropriation_2025.pdf",
    2026: SOURCES / "appropriation_2026.pdf",
}
SOURCE_IDS = {2024: "appropriation-2024", 2025: "appropriation-2025", 2026: "appropriation-2026"}

# First page (1-based, physical PDF page) of each ministry's summary table. 2026 pages are the
# table-of-contents page + 31; 2025 has no table of contents, so its pages were found by heading.
START_PAGES: dict[int, dict[str, int]] = {
    2025: {
        "Defence": 29,
        "Interior": 280,
        "Police": 317,
        "Agriculture": 428,
        "Transport": 1017,
        "Power": 1059,
        "Works": 1141,
        "Housing": 1198,
        "Water Resources": 1231,
        "Justice": 1349,
        "Youth": 1383,
        "Education": 1419,
        "Health": 1842,
        "Environment": 2078,
        "Humanitarian Affairs": 2162,
    },
    2026: {
        "Defence": 67,
        "Interior": 322,
        "Police": 358,
        "Agriculture": 514,
        "Transport": 1369,
        "Power": 1438,
        "Works": 1523,
        "Housing": 1603,
        "Water Resources": 1638,
        "Justice": 1775,
        "Youth": 1809,
        "Education": 1848,
        "Health": 2269,
        "Environment": 2522,
        "Humanitarian Affairs": 2590,
    },
}

# Owner rulings on conflicts found in the source documents: (year, ministry) -> which printed line
# to use, "ministry" or "total". Filled in only after the owner decides (design §6.2); the owner
# accepted these three on 2026-12-26. Each is also described in data/README.md.
RESOLUTIONS: dict[tuple[int, str], str] = {
    # Police p358: the total line carries one agency's misprint (4 bn) and doesn't add up;
    # the ministry line does.
    (2026, "Police"): "ministry",
    # Education p1848 vs p1853: the ministry line (2,398.8 bn) disagrees with the total line
    # (2,558.6 bn); the 268 agency lines add up to the total line.
    (2026, "Education"): "total",
    # Health p2269/p2273: the ministry and total lines agree (2,506.2 bn); the agency lines
    # add up to 1 bn less.
    (2026, "Health"): "ministry",
}

COLUMNS = ("PERSONNEL", "OVERHEAD", "CAPITAL", "TOTAL")
AMOUNT = re.compile(r"^\d{1,3}(?:,\d{3})+$|^0$")
# An agency code: 10 digits, sometimes printed with 9 (leading 0 dropped) or run together with
# the row number ("10252001001"). Amounts always contain commas, so they never match.
AGENCY_CODE = re.compile(r"\d{9,}")
# A numbered agency line ("27.0521026003 ..."): how a summary table continues onto a page that
# doesn't repeat the column header. Line-item pages show codes too, but never numbered like this.
NUMBERED_AGENCY = re.compile(r"^\s*\d+\.\s*\d{9,}", re.MULTILINE)
MAX_SUMMARY_PAGES = 12


@dataclass
class Line:
    """One printed line of a summary table: its amounts by column, and its text label."""

    page: int
    label: str
    amounts: dict[str, int]

    def get(self, column: str) -> int | None:
        return self.amounts.get(column)

    def is_complete(self) -> bool:
        """True when all four columns can be read (a blank column counts as 0 if that adds up)."""
        values = [self.get(c) for c in COLUMNS]
        if None not in values:
            return True
        if self.get("TOTAL") is None:
            return False
        filled = {c: self.get(c) or 0 for c in COLUMNS}
        if filled["PERSONNEL"] + filled["OVERHEAD"] + filled["CAPITAL"] == filled["TOTAL"]:
            self.amounts = filled
            return True
        return False

    def adds_up(self) -> bool:
        return (
            self.is_complete()
            and abs(
                self.amounts["PERSONNEL"]
                + self.amounts["OVERHEAD"]
                + self.amounts["CAPITAL"]
                - self.amounts["TOTAL"]
            )
            <= TOLERANCE
        )


@dataclass
class Extraction:
    """What was found for one ministry in one year, and anything that didn't check out."""

    year: int
    ministry: str
    published_name: str
    ministry_line: Line | None = None
    total_line: Line | None = None
    agencies: list[Line] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def _header_centres(words: list[dict]) -> dict[str, float] | None:
    """Find the summary-table header (PERSONNEL, OVERHEAD, CAPITAL on one line, then ALLOCATION)."""
    found: dict[str, dict] = {}
    for w in words:
        text = w["text"].upper()
        if text in ("PERSONNEL", "OVERHEAD", "CAPITAL") and text not in found:
            found[text] = w
        if text == "ALLOCATION" and "TOTAL" not in found:
            found["TOTAL"] = w
    if len(found) < 4:
        return None
    tops = [found[c]["top"] for c in ("PERSONNEL", "OVERHEAD", "CAPITAL")]
    if max(tops) - min(tops) > 3:  # not one header line: a line-item page, not a summary table
        return None
    return {c: (found[c]["x0"] + found[c]["x1"]) / 2 for c in COLUMNS}


def _lines(words: list[dict]) -> list[list[dict]]:
    """Group words into printed lines by their vertical position."""
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]["top"]) <= 3:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(line, key=lambda w: w["x0"]) for line in lines]


def _read_page(
    page: pdfplumber.page.Page, number: int, previous: dict[str, float] | None = None
) -> tuple[list[Line], dict[str, float]] | None:
    """Read one summary-table page into Lines (and the column centres used), or return None.

    A page with its own header uses that header. A page without one is read with the previous
    page's column positions, but only if it continues the agency list (``NUMBERED_AGENCY``).
    """
    words = page.extract_words()
    centres = _header_centres(words)
    if centres is not None:
        header_top = min(w["top"] for w in words if w["text"].upper() == "PERSONNEL")
    elif previous is not None and NUMBERED_AGENCY.search(page.extract_text() or ""):
        centres, header_top = previous, 0.0
    else:
        return None
    result = []
    for line in _lines([w for w in words if w["top"] > header_top + 2]):
        numbers = [w for w in line if AMOUNT.match(w["text"])]
        text = " ".join(w["text"] for w in line)
        if len(numbers) < 2:
            # An agency's code with its amounts printed on the next line: keep it as a marker,
            # so extract() can give it those amounts. Other short lines (labels, page footers
            # such as "Page 291", the rest of a long name) are skipped.
            if AGENCY_CODE.search(text):
                result.append(Line(page=number, label=text, amounts={}))
            continue
        amounts: dict[str, int] = {}
        for w in numbers:
            centre = (w["x0"] + w["x1"]) / 2
            column = min(centres, key=lambda c: abs(centres[c] - centre))
            amounts[column] = int(w["text"].replace(",", ""))
        label = " ".join(w["text"] for w in line if w not in numbers)
        result.append(Line(page=number, label=label, amounts=amounts))
    return result, centres


def _published_name(page: pdfplumber.page.Page) -> str:
    """The ministry name printed under 'Federal Government of Nigeria' at the top of the table."""
    lines = [line.strip() for line in (page.extract_text() or "").splitlines() if line.strip()]
    for i, line in enumerate(lines[:-1]):
        if line.startswith("Federal Government of Nigeria"):
            return lines[i + 1]
    return ""


def extract(pdf: pdfplumber.PDF, year: int, ministry: str, start: int) -> Extraction:
    """Read one ministry's summary table, starting at physical page ``start``."""
    result = Extraction(year, ministry, _published_name(pdf.pages[start - 1]))
    lines: list[Line] = []
    centres: dict[str, float] | None = None
    for number in range(start, start + MAX_SUMMARY_PAGES):
        read = _read_page(pdf.pages[number - 1], number, centres)
        if read is None:
            break
        page_lines, centres = read
        lines.extend(page_lines)

    seen_agency = False
    trailing: list[Line] = []
    for line in lines:
        if AGENCY_CODE.search(line.label):
            seen_agency = True
            result.agencies.append(line)
            trailing = []
        elif seen_agency and result.agencies and not result.agencies[-1].amounts:
            # The amounts of an agency whose code was printed on the line above.
            result.agencies[-1].amounts = line.amounts
        elif not seen_agency:
            if result.ministry_line is None and line.adds_up():
                result.ministry_line = line
        else:
            trailing.append(line)
    complete = [line for line in trailing if line.adds_up()]
    result.total_line = complete[-1] if complete else None

    _check(result)
    return result


def _check(result: Extraction) -> None:
    """Record every arithmetic disagreement in the printed table (design §6.2)."""
    if result.total_line is None:
        result.issues.append("no printed total line that adds up was found")
        return
    total = result.total_line.amounts["TOTAL"]
    if result.ministry_line is not None:
        ministry_total = result.ministry_line.amounts["TOTAL"]
        if abs(ministry_total - total) > TOLERANCE:
            result.issues.append(
                f"ministry line {ministry_total:,} (p{result.ministry_line.page}) != "
                f"total line {total:,} (p{result.total_line.page})"
            )
    for agency in result.agencies:
        if not agency.adds_up():
            result.issues.append(f"agency line does not add up (p{agency.page}): {agency.label}")
    agency_sum = sum(a.amounts.get("TOTAL", 0) for a in result.agencies)
    if abs(agency_sum - total) > TOLERANCE:
        result.issues.append(f"agencies add up to {agency_sum:,}, total line says {total:,}")


def chosen_line(result: Extraction) -> Line | None:
    """The printed line to use: an owner ruling if there is one, else the line that checks out."""
    ruling = RESOLUTIONS.get((result.year, result.ministry))
    if ruling == "ministry":
        return result.ministry_line
    if ruling == "total":
        return result.total_line
    if result.issues:
        return None
    return result.ministry_line or result.total_line


def read_transcribed_2024() -> list[dict[str, str]]:
    """Ministry lines typed by eye from the scanned 2024 Act, checked with the same arithmetic."""
    with TRANSCRIBED_2024.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        p, o, c, t = (int(row[k]) for k in ("personnel", "overhead", "capital", "total"))
        if abs(p + o + c - t) > TOLERANCE:
            raise SystemExit(f"2024 transcription does not add up for {row['ministry']}: {row}")
    return rows


def main() -> int:
    output_rows: list[dict[str, object]] = []
    problems = 0

    for row in read_transcribed_2024():
        output_rows.append(
            {
                "year": 2024,
                "ministry": row["ministry"],
                "ministry_as_published": row["ministry_as_published"],
                "recurrent": int(row["personnel"]) + int(row["overhead"]),
                "capital": int(row["capital"]),
                # design §6.2: total is recurrent + capital (the printed total was checked above)
                "total": int(row["personnel"]) + int(row["overhead"]) + int(row["capital"]),
                "source": SOURCE_IDS[2024],
            }
        )

    for year, pdf_path in PDFS.items():
        with pdfplumber.open(pdf_path) as pdf:
            for ministry, start in START_PAGES[year].items():
                result = extract(pdf, year, ministry, start)
                line = chosen_line(result)
                status = "OK" if not result.issues else "CONFLICT"
                print(f"{year} {ministry:22} {status:8} {result.published_name}")
                for issue in result.issues:
                    print(f"      - {issue}")
                if line is None:
                    problems += 1
                    continue
                a = line.amounts
                print(f"      using p{line.page}: total {a['TOTAL']:,}")
                output_rows.append(
                    {
                        "year": year,
                        "ministry": ministry,
                        "ministry_as_published": result.published_name,
                        "recurrent": a["PERSONNEL"] + a["OVERHEAD"],
                        "capital": a["CAPITAL"],
                        # design §6.2: total is recurrent + capital; the printed total may differ
                        # by rounding (within TOLERANCE, already checked)
                        "total": a["PERSONNEL"] + a["OVERHEAD"] + a["CAPITAL"],
                        "source": SOURCE_IDS[year],
                    }
                )

    if problems:
        print(f"\n{problems} ministry tables need an owner decision; nothing was written.")
        return 1

    output_rows.sort(key=lambda r: (r["year"], r["ministry"]))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"\nWrote {len(output_rows)} rows to {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
