"""Command-line interface: `policy-qa <command>`.

A thin layer: parse arguments, call the pipeline, print results. No logic lives here.
"""

import typer

app = typer.Typer(help="Policy & Budget Q&A Assistant")


@app.callback()
def main() -> None:
    """Runs before every command. Turns `app` into a command group, so subcommands can be added."""
