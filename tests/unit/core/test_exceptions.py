"""Tests for the project's error hierarchy."""

from policy_qa.core.exceptions import DataValidationError, PolicyQAError


def test_data_validation_error_is_a_policy_qa_error() -> None:
    """The CLI catches PolicyQAError, so bad data files get a friendly message, not a traceback."""
    assert issubclass(DataValidationError, PolicyQAError)
