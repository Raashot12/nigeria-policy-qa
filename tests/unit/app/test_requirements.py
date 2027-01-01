"""The host installs the app from requirements.txt, not uv.lock: the two must agree."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REQUIREMENTS = ROOT / "src" / "policy_qa" / "app" / "requirements.txt"
LOCK = (ROOT / "uv.lock").read_text(encoding="utf-8")


def lines() -> list[str]:
    text = REQUIREMENTS.read_text(encoding="utf-8")
    return [line for line in text.splitlines() if line and not line.startswith("#")]


def test_requirements_match_uv_lock() -> None:
    locked = {package["name"]: package["version"] for package in tomllib.loads(LOCK)["package"]}
    pinned = [line for line in lines() if not line.startswith("torch @ ")]
    assert pinned
    for line in pinned:
        name, version = line.split("==")
        assert locked[name] == version, name


def test_requirements_cover_the_project() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    needed = {re.split(r"[ ;<>=]", item)[0] for item in project["dependencies"]}
    needed |= {re.split(r"[<>=]", item)[0] for item in project["optional-dependencies"]["app"]}
    needed -= {"typer"}  # only the command line uses it
    assert {re.split(r"==| @ ", line)[0] for line in lines()} == needed


def test_torch_for_each_python() -> None:
    """The host chooses the Python version. The hosting trial failed with a file for only one."""
    torch = [line for line in lines() if line.startswith("torch @ ")]
    for minor in (12, 13, 14):
        (line,) = (line for line in torch if f'python_version == "3.{minor}"' in line)
        url = line.removeprefix("torch @ ").split(" ;")[0]
        assert f"cp3{minor}-cp3{minor}-manylinux" in url and "%2Bcpu" in url
        assert url in LOCK
