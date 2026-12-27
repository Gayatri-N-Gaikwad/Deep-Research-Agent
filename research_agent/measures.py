"""Tell a total, a growth rate and a share apart, in a question and in a claim.

TODO (when the Hindi/Marathi work starts): add Hindi and Marathi words.
"""

import re

from research_agent.comparability import METRIC_WORDS, metrics_in
from research_agent.figures import figures_in
from research_agent.indic_text import fold

_COUNTED = "|".join(METRIC_WORDS.values())
_GROWTH_WORD = r"growth|gr[eo]w(?:s|n|ing)?|rose|rises?|risen|increas\w+|decreas\w+|declin\w+|fell|year[\s-](?:over|on)[\s-]year|yoy"
_GROWTH = re.compile(rf"\b(?:{_GROWTH_WORD})\b", re.IGNORECASE)
_SHARE = re.compile(r"\bshares?\b|(?:%|per\s?cent)\s+of\b|\bin (?:five|four|three|ten)\b", re.IGNORECASE)
# "the growth of smartphone shipments", "what share of new cars sold": no total is asked for.
_OF_COUNTED = re.compile(
    rf"\b(?:growth|shares?)(?:\s+rates?)?\s+(?:of|in)\s+(?:[\w-]+\s+){{0,5}}?(?:{_COUNTED})\b"
    rf"|\b(?:{_COUNTED})\s+(?:shares?|{_GROWTH_WORD})\b",
    re.IGNORECASE,
)
_TOTAL = re.compile(r"\btotals?\b|\bvolumes?\b", re.IGNORECASE)
_COUNT_ASKED = re.compile(r"\bhow many\b|\bunits\b", re.IGNORECASE)
_WORLD = re.compile(r"\bglobal(?:ly)?\b|\bworld(?:wide)?\b", re.IGNORECASE)
_CLAUSE_END = re.compile(r"[,;]\s+")
_REGION = re.compile(
    r"\bEurop(?:e|ean)\b|\bEU\b|\bChin(?:a|ese)\b|\bUS\b|\bU\.S\.|\bUnited States\b|\bNorth America\b|\bIndian?\b|\bAsian?\b"
)


def _is_worldwide(text: str) -> bool:
    """Return True unless every total stands with a region's name and nothing says "global"."""
    if _WORLD.search(text) or not _REGION.search(text):
        return True
    part = ""
    for clause in _CLAUSE_END.split(text):
        part += f" {clause}"
        if any(not figure.is_percent for figure in figures_in(clause)):
            if not _REGION.search(part):
                return True
            part = ""
    return False


def kinds_in(text: str) -> set[str]:
    """Return the kinds a sentence names; "the trackers differ" names none."""
    text = fold(text)
    kinds = {kind for kind, pattern in (("growth", _GROWTH), ("share", _SHARE)) if pattern.search(text)}
    return kinds or ({"total"} if _TOTAL.search(text) or metrics_in(text) else set())


def kinds_asked(sentence: str) -> set[str]:
    """Return which kinds of figure a sentence of the question asks for; empty when unclear."""
    text = fold(sentence)
    rest = _OF_COUNTED.sub(" ", text)
    kinds = kinds_in(text) - {"total"}
    if metrics_in(rest) or _COUNT_ASKED.search(rest):
        kinds.add("global_total" if _WORLD.search(text) else "total")
    return kinds


def kinds_given(claim: str) -> set[str]:
    """Return which kinds of figure a claim states."""
    text = fold(claim)
    figures = figures_in(text)
    totals = [figure for figure in figures if not figure.is_percent]
    kinds: set[str] = set()
    if totals:
        kinds.add("total")
        if _is_worldwide(text):
            kinds.add("global_total")
    if len(figures) > len(totals):
        kinds |= kinds_in(text) - {"total"} or {"growth", "share"}
    return kinds
