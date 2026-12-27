"""Shared source tiers: how much the statement policy may rely on a page's site.

"unrated" means that nobody has judged the site; it is not a guess in either direction.
"""

import re
from typing import Literal
from urllib.parse import urlsplit

from research_agent.organization_config import ORGANIZATION_DOMAINS, organization_owns_domain
from research_agent.source_types import classify_source, host_matches_domain, normalize_host
from research_agent.url_rules import is_listing_page

SourceTier = Literal["authoritative", "reputable", "low", "unrated"]

# Each domain covers itself and its subdomains, never a part of another name. Government, academic
# and .int sites and the configured organizations' own domains are authoritative without a listing.
# Chosen 2026-12-25: official bodies whose domains the rules above do not recognise.
AUTHORITATIVE_DOMAINS = ("europa.eu", "un.org")
# Chosen 2026-12-25 from general knowledge, approved by the project owner: established newsrooms and
# science or data publishers with editorial standards; not a measured ranking.
REPUTABLE_DOMAINS = (
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "ft.com", "economist.com", "bloomberg.com",
    "wsj.com", "nytimes.com", "theguardian.com", "nature.com", "science.org", "ourworldindata.org",
    "thehindu.com", "indianexpress.com", "business-standard.com", "livemint.com", "heise.de",
)
# TODO (when the Hindi/Marathi work starts, not before): get approval for loksatta.com, lokmat.com,
# maharashtratimes.com, esakal.com, jagran.com, amarujala.com and livehindustan.com, and decide on
# bhaskar.com and jansatta.com. Add them together with Devanagari agency credits in
# source_origins.py, Devanagari opinion labels and the "sampadkiya" path segment below.

# Chosen 2026-12-25 from this project's own search results, approved by the project owner:
# lead-generation and content-farm sites. grokipedia.com, approved 2026-12-26, is an
# encyclopedia written by an AI. User-generated sites and listing pages are low too.
LOW_TIER_DOMAINS = (
    "freereports.online", "fourweekmba.com", "actowizsolutions.com", "momentleads.com", "grokipedia.com",
)


# Pages on a reputable domain that are not its own reporting. Checked 2026-12-25 against the home
# pages that could be opened; Reuters, AP, FT, Economist, Bloomberg, WSJ and NYT blocked the check.
_NOT_REPORTING_SEGMENT = re.compile(
    r"opinions?|op-?ed|editorials?|columns?|columnists?|commentisfree|meinung|blogs?|letters|breakingviews"
    r"|leaders|by-invitation|sponsored(?:-content)?|partner-?content|paid-?posts?|advertorials?|storyworks"
    r"|brand-?(?:stories|content|posts?|hub)|press-releases?(?:-[a-z]+)?"
)
_NOT_REPORTING_HOST = re.compile(r"(?:brandstories|brandhub|paidpost|partners|sponsored)\.")
_KIND = r"(?:opinion|op-ed|editorial|commentary|sponsored|paid post|advertorial|press release)"
_NOT_REPORTING_TITLE = re.compile(rf"^\s*{_KIND}\s*[|:\u2013\u2014-]|[|:\u2013\u2014-]\s*{_KIND}\s*$", re.IGNORECASE)
_NOT_REPORTING_TEXT = re.compile(
    r"/PRNewswire/|\(BUSINESS WIRE\)|\(GLOBE NEWSWIRE\)"
    r"|(?i:\b(?:sponsored|partner|brand|paid) content\b|\bpaid post\b|\badvertorial\b)"
)


def _is_reporting(url: str, title: str, content: str) -> bool:
    """Return False for a page marked as opinion, sponsored or a press release."""
    parts = urlsplit(url.lower())
    return not (
        any(_NOT_REPORTING_SEGMENT.fullmatch(segment) for segment in parts.path.split("/"))
        or _NOT_REPORTING_HOST.match(normalize_host(url))
        or _NOT_REPORTING_TITLE.search(title)
        or _NOT_REPORTING_TEXT.search(content)
    )


def _matches(host: str, domains: tuple[str, ...]) -> bool:
    return any(host_matches_domain(host, domain) for domain in domains)


def source_tier(url: str, title: str = "", content: str = "") -> SourceTier:
    """Return the tier of a page; its title and content can show that it is not reporting."""
    host = normalize_host(url)
    kind = classify_source(host)
    if kind == "user_generated" or _matches(host, LOW_TIER_DOMAINS) or is_listing_page(url):
        return "low"
    if (
        kind == "government_academic"
        or _matches(host, AUTHORITATIVE_DOMAINS)
        or any(organization_owns_domain(organization, host) for organization in ORGANIZATION_DOMAINS)
    ):
        return "authoritative"
    if _matches(host, REPUTABLE_DOMAINS) and _is_reporting(url, title, content):
        return "reputable"
    return "unrated"
