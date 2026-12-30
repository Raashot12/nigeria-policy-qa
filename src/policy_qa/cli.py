"""Command-line interface: `policy-qa <command>`.

A thin layer: parse arguments, call the pipeline, print results. No logic lives here.
"""

import re
import textwrap
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from pydantic import ValidationError

from policy_qa import pipeline
from policy_qa.analysis.budget import change_between, to_real_terms, top_n
from policy_qa.config import get_settings
from policy_qa.core.exceptions import PolicyQAError, QueryError
from policy_qa.evaluation import answers as answer_eval
from policy_qa.evaluation.run_eval import evaluate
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


# --- the document library (Stage 3) --------------------------------------------------------

# Characters that old Windows consoles can't print, and their plain-ASCII stand-ins.
ASCII_STAND_INS = str.maketrans(
    {
        "\u20a6": "N",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


@app.command()
def index(
    langchain: Annotated[
        bool, typer.Option("--langchain", help="Build the LangChain version's index instead.")
    ] = False,
) -> None:
    """Read the documents listed in data/corpus/sources.csv and build the search index.

    Run it once, and again whenever a document or a search setting changes. It reads every
    document, cuts it into passages and turns each passage into a vector (about a minute).
    """
    typer.echo("Reading the documents and building the search index...")
    try:
        settings = get_settings()
        if langchain:
            lc = pipeline.langchain_part("index")
            summary = lc.build_langchain_index(settings, lc.make_embeddings(settings))
        else:
            summary = pipeline.build_index(settings)
    except PolicyQAError as error:
        raise _fail(error) from error
    typer.echo(
        f"Indexed {summary.documents} documents, {summary.pages} pages, {summary.chunks} passages"
    )


@app.command()
def find(
    question: Annotated[str, typer.Argument(help="A question or topic, in your own words.")],
    k: Annotated[int, typer.Option("--k", help="Maximum number of passages.")] = 5,
    method: Annotated[
        str | None,
        typer.Option("--method", help="semantic, bm25, hybrid, keyword or langchain."),
    ] = None,
    keyword: Annotated[
        bool, typer.Option("--keyword", help="Same as --method keyword (Stage 1's search).")
    ] = False,
) -> None:
    """Find the passages of the document library that best match QUESTION.

    Each result shows its score, the document and the page it comes from; bm25 and hybrid
    results also say why they were found.
    """
    try:
        settings = get_settings()
        default = "langchain" if settings.backend == "langchain" else settings.search_method
        chosen = "keyword" if keyword else (method or default)
        if chosen not in (*pipeline.BACKENDS, "langchain"):
            raise QueryError(
                f"--method must be semantic, bm25, hybrid, keyword or langchain, not {chosen!r}"
            )
        backend = chosen
        hits = pipeline.find(question, k, backend, settings)
        labels = pipeline.document_labels(settings)
    except PolicyQAError as error:
        raise _fail(error) from error

    if not hits:
        typer.echo(f"No matches for: {_ascii(question)}")
        return
    for rank, hit in enumerate(hits, start=1):
        why = f"  [{_ascii(hit.explanation)}]" if backend in ("bm25", "hybrid", "langchain") else ""
        typer.echo(
            f"{rank}. ({hit.score:.2f})  {_where(labels, hit.chunk.doc_id, hit.chunk.page)}{why}"
        )
        typer.echo(
            textwrap.fill(
                _ascii(hit.chunk.text), width=96, initial_indent="   ", subsequent_indent="   "
            )
        )
        typer.echo("")


@app.command("eval")
def eval_command(
    retriever: Annotated[
        str,
        typer.Option(
            "--retriever", help="keyword, semantic, bm25, hybrid, langchain, both or all."
        ),
    ] = "both",
    split: Annotated[
        str, typer.Option("--split", help="dev (for improving), or test (the final check).")
    ] = "dev",
    details: Annotated[
        bool, typer.Option("--details", help="List each question that went wrong.")
    ] = False,
    answers: Annotated[
        bool,
        typer.Option(
            "--answers", help="Score written answers (calls the Claude API: costs money)."
        ),
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", help="With --answers: don't ask before calling the model.")
    ] = False,
    threshold_report: Annotated[
        bool,
        typer.Option("--threshold-report", help="With --answers: best search scores only (free)."),
    ] = False,
) -> None:
    """Score search on the golden questions (recall@5 and MRR), or with --answers, the answers.

    recall@5 is the share of questions whose right page is in the top 5 results, recall@20 in the
    top 20 (the passages the model reads); MRR is the
    average of 1/rank of the first right result (1.0 = always first).
    """
    if answers:
        _eval_answers(split, details=details, yes=yes, threshold_only=threshold_report)
        return
    choices: dict[str, list[pipeline.Backend]] = {
        "keyword": ["keyword"],
        "semantic": ["semantic"],
        "bm25": ["bm25"],
        "hybrid": ["hybrid"],
        "both": ["keyword", "semantic"],
        "langchain": ["langchain"],
        "all": list(pipeline.BACKENDS),
    }
    try:
        if retriever not in choices:
            raise QueryError(
                "--retriever must be keyword, semantic, bm25, hybrid, langchain, both or all, "
                f"not {retriever!r}"
            )
        settings = get_settings()
        if pipeline.has_langchain_index(settings):
            choices["all"].append("langchain")
        reports = evaluate(settings, choices[retriever], split)
    except PolicyQAError as error:
        raise _fail(error) from error

    typer.echo(f"{'Retriever':<12}{'Questions':<9}{'recall@5':>10}{'recall@20':>11}{'MRR':>7}")
    for report in reports:
        typer.echo(
            f"{report.name:<12}{report.questions:>9}{report.recall_at_5:>10.2f}"
            f"{report.recall_at_20:>11.2f}{report.mrr:>7.2f}"
        )
    if not details:
        return
    for report in reports:
        typer.echo(f"\n{report.name}: {len(report.misses)} missed (right page not in the top 5)")
        for miss in report.misses:
            q = miss.question
            got = ", ".join(f"{h.chunk.doc_id}:p{h.chunk.page}" for h in miss.top_hits) or "nothing"
            pages = ",".join(str(page) for page in q.pages)
            typer.echo(f"MISS {q.id}: {_ascii(q.question)}")
            typer.echo(f"  expected {q.doc_id} p{pages}; got {got}")


def _eval_answers(split: str, *, details: bool, yes: bool, threshold_only: bool) -> None:
    """``policy-qa eval --answers``: ask first, then score the written answers."""
    try:
        settings = get_settings()
        if threshold_only:
            report = answer_eval.threshold_report(settings, split)
            typer.echo("Best passage similarity, answerable questions:")
            for qid, score in report.answerable:
                typer.echo(f"  {qid:<5}{score:.2f}")
            typer.echo("Best passage similarity, unanswerable questions:")
            for qid, score in report.unanswerable:
                typer.echo(f"  {qid:<5}{score:.2f}")
            typer.echo(
                f"Suggested threshold: {report.suggested:.2f} "
                f"(current: {settings.answer_min_similarity:.2f})"
            )
            return
        calls = answer_eval.model_calls_needed(settings, split)
        cost = answer_eval.estimated_cost(settings.llm_model, settings.answer_passages, calls)
        question = (
            f"This will make {calls} calls to {settings.llm_model} (about US${cost:.2f}). Continue?"
        )
        if settings.backend == "langchain":
            typer.echo("Backend: langchain")
        else:
            typer.echo(f"Search method: {settings.search_method}")
        if not yes and not typer.confirm(question, default=False):
            typer.echo("Cancelled: no model calls were made.")
            return
        if yes:
            typer.echo(question + " (--yes)")
        result = answer_eval.evaluate_answers(settings, split)
        saved = answer_eval.save_records(settings, split, result)
    except PolicyQAError as error:
        raise _fail(error) from error

    n = result.answerable

    def share(count: int) -> float:
        return count / n if n else 0.0

    typer.echo(
        f"{'Answers':<12}{'Questions':<9}{'correct':>9}{'cited right':>13}"
        f"{'not found':>11}{'unverified':>12}"
    )
    typer.echo(
        f"{'answers':<12}{n:>9}{result.answer_correctness:>9.2f}{result.citation_accuracy:>13.2f}"
        f"{share(result.wrongly_not_found):>11.2f}{share(result.unverified):>12.2f}"
    )
    said = result.correct_not_found / result.unanswerable if result.unanswerable else 0.0
    typer.echo(f"{'Unanswerable':<14}{'Questions':<9}{'said not found':>16}")
    typer.echo(f"{'unanswerable':<14}{result.unanswerable:>9}{said:>16.2f}")
    typer.echo(f"Every answer saved to {saved}")
    if not details:
        return
    for detail in result.details:
        typer.echo(f"\n{detail.kind.upper()} {detail.question_id}: {_ascii(detail.question)}")
        typer.echo(
            textwrap.fill(
                _ascii(_plain(detail.answer.text)),
                width=96,
                initial_indent="  answer: ",
                subsequent_indent="          ",
            )
        )
        cited = ", ".join(f"{c.doc_id}:p{c.page}" for c in detail.answer.citations) or "nothing"
        typer.echo(f"  cited: {cited}")


EXCERPT_CHARS = 160


@app.command("ask")
def ask_command(
    question: Annotated[str, typer.Argument(help="Your question, in plain English.")],
) -> None:
    """Answer QUESTION from the document library, citing each source as [n].

    Calls the Claude API (roughly 2-4 US cents a question with the default model and 20
    passages). Sign in first with `ant auth login`, or set ANTHROPIC_API_KEY in your terminal.
    """
    try:
        settings = get_settings()
        answer = pipeline.ask(question, settings)
        labels = pipeline.document_labels(settings)
    except PolicyQAError as error:
        raise _fail(error) from error

    if answer.status == "not_found":
        typer.echo(answer.text)
        return
    if answer.status == "unverified":
        typer.echo(
            "Could not produce an answer whose citations and figures check out. "
            "The closest passages are:"
        )
        for rank, hit in enumerate(answer.hits[:3], start=1):
            typer.echo(
                f"{rank}. ({hit.score:.2f})  {_where(labels, hit.chunk.doc_id, hit.chunk.page)}"
            )
            typer.echo(_wrap(hit.chunk.text))
            typer.echo("")
        return

    typer.echo(textwrap.fill(_ascii(_plain(answer.text)), width=96))
    typer.echo("")
    typer.echo("Sources:")
    for citation in sorted(answer.citations, key=lambda c: c.number):
        excerpt = (
            citation.quote
            if len(citation.quote) <= EXCERPT_CHARS
            else (citation.quote[:EXCERPT_CHARS].rstrip() + "...")
        )
        typer.echo(f"[{citation.number}] {_where(labels, citation.doc_id, citation.page)}")
        typer.echo(
            textwrap.fill(
                _ascii(" ".join(excerpt.split())),
                width=96,
                initial_indent="    ",
                subsequent_indent="    ",
            )
        )


def _where(labels: tuple[dict[str, str], dict[str, str]], doc_id: str, page: int | None) -> str:
    """'<title>, page <p>', or '<title>, web page' for a web page, in ASCII."""
    titles, formats = labels
    where = "web page" if formats.get(doc_id) == "html" else f"page {page}"
    return f"{_ascii(titles.get(doc_id, doc_id))}, {where}"


def _plain(text: str) -> str:
    """Remove Markdown emphasis (**bold**, *italic*, __bold__) that a terminal would show raw."""
    return re.sub(r"(\*\*|__|\*)(?=\S)(.+?)(?<=\S)\1", r"\2", text)


def _wrap(text: str) -> str:
    return textwrap.fill(_ascii(text), width=96, initial_indent="   ", subsequent_indent="   ")


def _ascii(text: str) -> str:
    """Make ``text`` plain ASCII, so it prints on any console (design: CLI output is ASCII)."""
    return text.translate(ASCII_STAND_INS).encode("ascii", "replace").decode("ascii")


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
