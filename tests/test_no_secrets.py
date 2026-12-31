"""The repo is public: nothing that looks like a key may ever be committed.

It runs with the other tests, and as a pre-commit hook, which stops the commit itself.
"""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KEYS = re.compile(
    r"sk-ant-[A-Za-z0-9_-]{8}"  # Anthropic
    r"|gh[pousr]_[A-Za-z0-9]{20}|github_pat_[A-Za-z0-9_]{20}"  # GitHub
    r"|hf_[A-Za-z0-9]{30}"  # Hugging Face
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"  # AWS
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def tracked_files() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode("utf-8")
    return [name for name in listed.split("\0") if name]


def test_no_keys_in_tracked_files() -> None:
    found = []
    for name in tracked_files():
        path = ROOT / name
        if path.is_file():  # a file deleted but not yet committed is still listed
            text = path.read_bytes().decode("utf-8", errors="ignore")
            found += [name] if KEYS.search(text) else []
    assert found == []  # names only: a failure must not print the key itself


def test_files_that_hold_keys_are_not_tracked() -> None:
    names = tracked_files()
    assert ".env" not in names
    assert ".streamlit/secrets.toml" not in names


@pytest.mark.parametrize("name", [".env", ".streamlit/secrets.toml"])
def test_files_that_hold_keys_are_ignored_by_git(name: str) -> None:
    assert subprocess.run(["git", "check-ignore", "-q", name], cwd=ROOT).returncode == 0


@pytest.mark.parametrize(
    "parts",
    [
        ("sk-", "ant-", "api03-abcdefgh"),
        ("gh", "p_", "a" * 36),
        ("AK", "IA", "A" * 16),
        ("-----BEGIN ", "PRIVATE", " KEY-----"),
    ],
)
def test_the_key_check_catches_a_planted_key(parts: tuple[str, ...]) -> None:
    """Joined here, so that this file doesn't contain anything that looks like a key."""
    assert KEYS.search(f'ANTHROPIC_API_KEY = "{"".join(parts)}"')
