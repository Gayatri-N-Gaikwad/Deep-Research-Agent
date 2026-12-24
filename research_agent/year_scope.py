"""Pure helpers for the years a text states and the years a research query targets."""

import re
from typing import Iterable

from research_agent.indic_text import DEVANAGARI, fold

_YEAR = r"(?:19|20)\d{2}"
# Skip amounts that look like years: "$2050", "2030%", "2000 units".
_STATED_YEAR = re.compile(
    rf"(?<![\d$\u20ac\u00a3\u20b9])({_YEAR})(?:[-/\u2013](\d{{2}}))?"
    r"(?!\d|%|[.,]\d|\s*(?:units|cars|vehicles|million|billion|trillion|percent|[kMGT]Wh?|km)\b)"
)
_RANGE = re.compile(
    rf"\b(?:between\s+({_YEAR})\s+and|({_YEAR})\s*(?:-|\u2013|to|through|until|से|ते))\s*({_YEAR})\b",
    re.IGNORECASE,
)
_OPEN_ENDED = re.compile(
    rf"\b(?:since|after|before|until|till|by|from|through|beyond|starting|up\s+to|pre|post)[\s-]+"
    rf"(?:in\s+|the\s+year\s+|early\s+|mid[\s-]|late\s+)?{_YEAR}\b"
    rf"|\b{_YEAR}(?:\+|\s+(?:onwards?|and\s+(?:later|beyond|earlier)))"
    rf"|\b{_YEAR}\s*(?:से|तक|के बाद|पासून|पर्यंत|नंतर)(?![{DEVANAGARI}])"
    r"|\b(?:last|past|next|coming|recent|previous)\s+(?:[\w-]+\s+)?(?:years|decades?)\b",
    re.IGNORECASE,
)


def stated_years(text: str) -> set[int]:
    """Return years written in text; a span such as 2024-25 counts as both years."""
    years: set[int] = set()
    for match in _STATED_YEAR.finditer(fold(text)):
        year = int(match.group(1))
        years.add(year)
        if match.group(2) and int(match.group(2)) == (year + 1) % 100:
            years.add(year + 1)
    return years


def _split_ranges(text: str) -> tuple[set[int], str]:
    """Return the expanded years of every closed range, and the text without those ranges."""
    years: set[int] = set()
    for match in _RANGE.finditer(text):
        years.update(range(int(match.group(1) or match.group(2)), int(match.group(3)) + 1))
    return years, _RANGE.sub(" ", text)


def data_years(text: str) -> set[int]:
    """Return the years a claim's data refers to, with ranges expanded.

    Open-ended years ("by 2030", "since 2015") are deadlines or start points, not data years.
    """
    years, rest = _split_ranges(fold(text))
    return years | stated_years(_OPEN_ENDED.sub(" ", rest))


def target_years(texts: Iterable[str]) -> set[int]:
    """Return the years a query asks about, with ranges expanded.

    Returns an empty set, meaning "do not filter", when no year is stated or when any
    text is open-ended ("since 2020", "by 2030", "the last five years").
    """
    years: set[int] = set()
    for text in texts:
        range_years, rest = _split_ranges(fold(text))
        if _OPEN_ENDED.search(rest):
            return set()
        years |= range_years | stated_years(rest)
    return years
