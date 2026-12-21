"""Project-specific errors.

All errors raised on purpose by policy_qa inherit from ``PolicyQAError``. That lets the CLI and
the app catch "expected" problems (a missing file, for example) and show a friendly message,
while real bugs still surface as normal tracebacks.
"""


class PolicyQAError(Exception):
    """Base class for every error this project raises on purpose."""


class DocumentLoadError(PolicyQAError):
    """A document could not be loaded: the file is missing, unreadable or empty."""


class QueryError(PolicyQAError, ValueError):
    """A search request is invalid: the query has no words, or ``k`` is below 1.

    It is also a ``ValueError``, because a bad argument value is exactly what it describes.
    """
