"""Small, dependency-free source category classifier shared across pipeline stages."""

from urllib.parse import urlsplit


USER_GENERATED_DOMAINS = (
    "instagram.com",
    "medium.com",
    "youtube.com",
    "facebook.com",
    "linkedin.com",
    "quora.com",
    "reddit.com",
    "x.com",
    "tiktok.com",
)


def _host(domain: str) -> str:
    value = str(domain or "").strip().lower().rstrip(".")
    if "://" in value:
        value = urlsplit(value).hostname or ""
    return value.removeprefix("www.")


def _matches_domain_or_subdomain(host: str, root: str) -> bool:
    return host == root or host.endswith(f".{root}")


def classify_source(domain: str) -> str:
    """Classify a hostname as government/academic, user generated, or other."""
    host = _host(domain)
    if not host:
        return "other"

    if any(_matches_domain_or_subdomain(host, root) for root in USER_GENERATED_DOMAINS):
        return "user_generated"

    labels = host.split(".")
    if host in {"gov", "edu", "int"} or host.endswith((".gov", ".edu", ".int")):
        return "government_academic"
    if len(labels) >= 2 and labels[-2] in ("ac", "gov"):
        return "government_academic"
    return "other"
