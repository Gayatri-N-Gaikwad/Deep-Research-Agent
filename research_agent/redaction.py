"""Remove API keys and provider account IDs from text that is saved, logged or printed."""

import logging
import os
import re

REMOVED = "[removed]"
# An ID has a digit or is long, so that words such as "org_support" or "user-friendly" stay.
_ACCOUNT_ID = r"(?:org|proj|user|acct)[_-](?:(?=[A-Za-z]*\d)[A-Za-z0-9]{5,}|[A-Za-z]{16,})"
_KEY_SHAPE = r"(?:gsk_|tvly-|nvapi-|sk-)[A-Za-z0-9_-]{12,}|AIza[A-Za-z0-9_-]{20,}"
_SECRET = re.compile(rf"\b(?:{_ACCOUNT_ID}|{_KEY_SHAPE})")


def redact(text: str) -> str:
    """Return text without the configured API keys, key-like strings and account IDs."""
    for name, secret in os.environ.items():
        if name.endswith("_API_KEY") and secret.strip():
            text = text.replace(secret.strip(), REMOVED)
    return _SECRET.sub(REMOVED, text)


class RedactingFormatter(logging.Formatter):
    """Redact the whole formatted record, including its arguments and traceback."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))
