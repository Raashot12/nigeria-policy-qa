"""One place to configure logging for the whole project.

Modules create their own logger with ``logging.getLogger(__name__)`` and never configure it
themselves. Only entry points (the CLI, the app) call ``configure_logging``.
"""

import logging

LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"

# Libraries that log every web request or model detail at INFO. Only their warnings are shown.
NOISY_LIBRARIES = ("httpx", "httpx2", "huggingface_hub", "sentence_transformers", "transformers")


def configure_logging(level: str = "INFO") -> None:
    """Send log messages at ``level`` and above to the console, in a short readable format."""
    logging.basicConfig(level=level.upper(), format=LOG_FORMAT, force=True)
    for name in NOISY_LIBRARIES:
        logging.getLogger(name).setLevel(max(logging.WARNING, logging.getLogger().level))
