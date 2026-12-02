"""Smoke test: proves the package is installed and importable."""

import policy_qa


def test_package_imports_and_has_version() -> None:
    assert policy_qa.__version__ == "0.1.0"
