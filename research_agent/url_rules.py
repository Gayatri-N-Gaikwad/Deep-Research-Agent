"""Dependency-free URL rules: redirect unwrapping and listing-page detection."""

import re
from urllib.parse import parse_qsl, urlsplit

from research_agent.source_types import host_matches_domain, normalize_host

_MAX_NESTED_REDIRECTS = 3
_CHECKPOINT_TARGET = re.compile(r"/___(https?:/.+)___\.")
_URLDEFENSE_TARGET = re.compile(r"/v3/__(https?:/.+?)__;")
_LISTING_SEGMENTS = {"search", "tag", "category"}
_SEARCH_PARAMS = {"q", "query", "search"}


def _redirect_target(url: str) -> str:
    """Return the target text of a known redirect service URL, or '' for any other URL."""
    parts = urlsplit(url)
    host = normalize_host(parts.hostname or "")
    params = dict(parse_qsl(parts.query))
    if host_matches_domain(host, "protect.checkpoint.com"):
        match = _CHECKPOINT_TARGET.search(url)
        return match.group(1) if match else ""
    if host_matches_domain(host, "urldefense.com"):
        match = _URLDEFENSE_TARGET.search(url)
        return match.group(1) if match else ""
    if host_matches_domain(host, "safelinks.protection.outlook.com"):
        return params.get("url", "")
    if host == "google.com" and parts.path == "/url":
        return params.get("q") or params.get("url", "")
    if host in ("l.facebook.com", "lm.facebook.com") and parts.path == "/l.php":
        return params.get("u", "")
    return ""


def unwrap_redirect(url: str) -> str:
    """Return the real address behind a known redirect link, or the URL unchanged."""
    current = url
    for _ in range(_MAX_NESTED_REDIRECTS):
        try:
            # Checkpoint collapses "https://" to "https:/" inside its links.
            target = re.sub(r"^(https?):/+", r"\1://", _redirect_target(current))
            parts = urlsplit(target)
        except ValueError:
            return current
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return current
        current = target
    return current


def is_listing_page(url: str) -> bool:
    """Return True for site searches and paginated, tag, or category listings."""
    try:
        parts = urlsplit(unwrap_redirect(url))
    except ValueError:
        return False
    segments = [segment for segment in parts.path.lower().split("/") if segment]
    if any(segment in _LISTING_SEGMENTS or segment.startswith("search.") for segment in segments):
        return True
    if any(a == "page" and b.isdigit() for a, b in zip(segments, segments[1:])):
        return True
    params = {name.lower() for name, _ in parse_qsl(parts.query)}
    # "s" is a site search only on the root page; elsewhere it is often a share parameter.
    return bool(params & _SEARCH_PARAMS) or (not segments and "s" in params)
