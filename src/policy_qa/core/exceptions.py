"""Project-specific errors.

All errors raised on purpose by policy_qa inherit from ``PolicyQAError``. That lets the CLI and
the app catch "expected" problems (a missing file, for example) and show a friendly message,
while real bugs still surface as normal tracebacks.
"""


class PolicyQAError(Exception):
    """Base class for every error this project raises on purpose."""


class DocumentLoadError(PolicyQAError):
    """A document could not be loaded: the file is missing, unreadable or empty."""


class DataValidationError(PolicyQAError):
    """A data file (such as a budget CSV) is missing, malformed or fails a consistency check."""


class QueryError(PolicyQAError, ValueError):
    """A request doesn't match the data or is invalid: a search query with no words, ``k`` below 1,
    or a year or ministry that isn't in the budget data.

    It is also a ``ValueError``, because a bad argument value is exactly what it describes.
    """


class ModelLoadError(PolicyQAError):
    """The embedding model could not be loaded (no internet for its download, or a wrong name)."""


class LLMError(PolicyQAError):
    """The language model couldn't answer: not signed in, offline, rate limited, refused, etc."""


class UsageLimitError(LLMError):
    """The account's own spending limit (or its credit) is used up, so no call can succeed."""
