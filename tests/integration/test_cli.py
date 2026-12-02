"""End-to-end tests of the `policy-qa` command line."""

from typer.testing import CliRunner

from policy_qa.cli import app

runner = CliRunner()


def test_help_works() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Policy & Budget Q&A Assistant" in result.output
