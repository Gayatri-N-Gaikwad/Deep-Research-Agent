"""Opt-in disk cache of first-pass plans and search results, for repeatable test runs.

Set RESEARCH_CACHE_DIR to turn it on. The standard value is ".research_cache", a git-ignored
folder in the repository; a folder outside it also works. Entries never expire: delete the
folder for fresh results. LLM answers other than the plan are not cached.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any, Optional

logger = logging.getLogger(__name__)

CACHE_DIR_ENV_VAR = "RESEARCH_CACHE_DIR"
STANDARD_CACHE_DIR = ".research_cache"
_REPOSITORY = Path(__file__).resolve().parents[1]


def cache_folder() -> Optional[Path]:
    """Return the configured folder, or None when the cache is off.

    A relative path starts at the repository, whatever the working directory is.
    """
    configured = os.getenv(CACHE_DIR_ENV_VAR, "").strip()
    if not configured:
        return None
    folder = (_REPOSITORY / Path(configured).expanduser()).resolve()
    if folder.is_relative_to(_REPOSITORY) and folder != _REPOSITORY / STANDARD_CACHE_DIR:
        raise ValueError(
            f"{CACHE_DIR_ENV_VAR} must be {STANDARD_CACHE_DIR!r}, which is git-ignored, "
            f"or a folder outside the repository: {folder}"
        )
    return folder


def _entry_path(kind: str, key: str) -> Optional[Path]:
    """Return the entry's file, or None when the cache is off."""
    folder = cache_folder()
    if folder is None:
        return None
    return folder / f"{kind}-{hashlib.sha256(key.encode('utf-8')).hexdigest()}.json"


def load(kind: str, key: str) -> Optional[Any]:
    """Return the cached value, or None when it is absent or the cache is off."""
    path = _entry_path(kind, key)
    if path is None:
        return None
    if not path.exists():
        logger.info("run_cache miss: %s %r", kind, key)
        return None
    logger.info("run_cache hit: %s %r", kind, key)
    return json.loads(path.read_text(encoding="utf-8"))["value"]


def save(kind: str, key: str, value: Any) -> None:
    """Store a value; the rename keeps parallel searches from reading half a file."""
    path = _entry_path(kind, key)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        json.dump({"key": key, "value": value}, stream, ensure_ascii=False)
    os.replace(temporary, path)
