"""Command-line interface: `policy-qa <command>`.

A thin layer: parse arguments, call the pipeline, print results. No logic lives here.
"""

import textwrap
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from pydantic import ValidationError

from policy_qa import pipeline
from policy_qa.analysis.budget import change_between, to_real_terms, top_n
from policy_qa.config import get_settings
from policy_qa.core.exceptions import PolicyQAError
from policy_qa.logging_setup import configure_logging

app = typer.Typer(help="Policy & Budget Q&A Assistant")
budget_app = typer.Typer(help="Explore the 2024-2026 federal budget by ministry.")
app.add_typer(budget_app, name="budget")

FileArg = Annotated[Path, typer.Argument(help="Path to a .txt document.")]
RealOpt = Annotated[
    bool, typer.Option("--real", help="Remove inflation: show amounts in 2024 prices.")
]

BILLION = 1_000_000_000


@app.callback()
def main() -> None:
    """Runs before every command. Turns `app` into a command group, so subcommands can be added."""
    try:
        settings = get_settings()
    except ValidationError as error:
        problems = "; ".join(
            f"POLICY_QA_{'_'.join(str(part) for part in e['loc']).upper()}: {e['msg']}"
            for e in error.errors()
        )
        raise _fail(Exception(f"Invalid setting. {problems}")) from error
    configure_logging(settings.log_level)


def _fail(error: Exception) -> typer.Exit:
    """Print a one-line error (never a traceback) and return the exit to raise."""
    typer.echo(f"Error: {error}", err=True)
    return typer.Exit(code=1)


@app.command()
def stats(
    file: FileArg,
    top: Annotated[int, typer.Option(min=1, help="How many top words to list.")] = 20,
) -> None:
    """Show word counts and the most frequent meaningful words in FILE."""
    try:
        result = pipeline.word_statistics(pipeline.load_document(file), top_n=top)
    except PolicyQAError as error:
        raise _fail(error) from error

    typer.echo(f"Total words: {result.total_words}")
    typer.echo(f"Unique words: {result.unique_words}")
    typer.echo("")
    for rank, (word, count) in enumerate(result.top_words, start=1):
        typer.echo(f"{rank:>3}. {word:<20} {count}")


@app.command()
def search(
    file: FileArg,
    keywords: Annotated[list[str], typer.Argument(help="One or more words to look for.")],
    k: Annotated[int, typer.Option("--k", min=1, help="Maximum number of results.")] = 10,
) -> None:
    """Find the sentences in FILE that contain KEYWORDS, best matches first.

    Matching is whole-word and exact (ignoring case and punctuation), so "subsidy" does not
    match "subsidies". Semantic search, which understands meaning, arrives in Stage 3.
    """
    query = " ".join(keywords)
    try:
        hits = pipeline.keyword_search(pipeline.load_document(file), query, k=k)
    except PolicyQAError as error:
        raise _fail(error) from error

    if not hits:
        typer.echo(f"No matches for: {query}")
        return

    for rank, hit in enumerate(hits, start=1):
        typer.echo(f"#{rank} [{hit.chunk.chunk_id}] score={hit.score:.2f} ({hit.explanation})")
        typer.echo(textwrap.indent(hit.chunk.text, "    "))
        typer.echo("")


# --- budget ---------------------------------------------------------------------------------


@budget_app.command("top")
def budget_top(
    year: Annotated[int, typer.Option(help="Budget year, e.g. 2026.")],
    n: Annotated[int, typer.Option("--n", min=1, help="How many ministries to list.")] = 10,
    real: RealOpt = False,
) -> None:
    """List the ministries with the largest budgets in YEAR."""
    column = "total_real" if real else "total"
    try:
        rows = top_n(_budget(real), year, n, column=column)
    except PolicyQAError as error:
        raise _fail(error) from error

    typer.echo(f"Top {len(rows)} ministries, {year} ({_units(real)})")
    for rank, row in enumerate(rows.to_dict("records"), start=1):
        amount = row[column] / BILLION
        typer.echo(f"{rank:>3}. {row['ministry']:<45} {amount:>10,.1f}")


@budget_app.command("change")
def budget_change(
    from_year: Annotated[int, typer.Option("--from", help="The earlier year.")],
    to_year: Annotated[int, typer.Option("--to", help="The later year.")],
    real: RealOpt = False,
) -> None:
    """Show how each ministry's budget changed between two years, biggest rise first."""
    column = "total_real" if real else "total"
    try:
        rows = change_between(_budget(real), from_year, to_year, column=column)
    except PolicyQAError as error:
        raise _fail(error) from error

    typer.echo(f"Change {from_year} -> {to_year} ({_units(real)})")
    for row in rows.to_dict("records"):
        before, after = row["from_value"] / BILLION, row["to_value"] / BILLION
        typer.echo(
            f"{row['ministry']:<45} {before:>10,.1f} -> {after:>10,.1f} {row['pct_change']:+8.1f}%"
        )


def _budget(real: bool) -> pd.DataFrame:
    """The curated budget, with the ``*_real`` columns added when ``real`` is true."""
    budget, facts = pipeline.load_budget_data(get_settings().data_dir)
    return to_real_terms(budget, facts) if real else budget


def _units(real: bool) -> str:
    return "billion naira, 2024 prices" if real else "billion naira"
