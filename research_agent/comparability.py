"""Find figures that differ without contradicting each other: other metrics, or revised forecasts.

TODO (when the Hindi/Marathi work starts): add Hindi and Marathi words to METRIC_WORDS.
"""

import re

from research_agent.answer_models import Statement
from research_agent.data_basis import covers_part_of_year
from research_agent.figures import Figure, figures_in, same_figure
from research_agent.indic_text import fold
from research_agent.year_scope import stated_years

METRIC_WORDS: dict[str, str] = {
    "sales": r"sales|sold",
    "registrations": r"registrations?|registered",
    "deliveries": r"deliver(?:y|ies|ed)",
    "shipments": r"shipments?|shipped",
    "production": r"production|produced|output",
}
_METRICS = {metric: re.compile(rf"\b(?:{words})\b", re.IGNORECASE) for metric, words in METRIC_WORDS.items()}
_NAME = re.compile(r"\b[A-Z]\w*")
_SHARE = re.compile(r"\bshare\b|(?:%|per\s?cent)\)?\s+of\b", re.IGNORECASE)


def metrics_in(text: str) -> set[str]:
    """Return what the text counts, such as sales or shipments."""
    return {metric for metric, pattern in _METRICS.items() if pattern.search(fold(text))}


def measures_differ(claim: str, own_text: str, opposing_text: str) -> bool:
    """Return True when both sides name what they count and have no such word in common.

    The sources' wording decides; the claim's is used only when its own source names no metric.
    """
    own, opposing = metrics_in(own_text) or metrics_in(claim), metrics_in(opposing_text)
    return bool(own and opposing) and not own & opposing


def forecasts_differ(first: Statement, second: Statement) -> bool:
    """Return True when one publisher forecasts different values for what looks like the same thing.

    That needs the same single source, years, names and metric, and figures of the same kind.
    """
    if not (first.is_forecast and second.is_forecast) or first.sources != second.sources or len(first.sources) != 1:
        return False
    texts = [fold(s.text) for s in (first, second)]
    if stated_years(texts[0]) != stated_years(texts[1]) or any(map(covers_part_of_year, texts)):
        return False
    source = re.compile(re.escape(fold(first.sources[0])), re.IGNORECASE)
    names = [{n.removesuffix("s") for n in _NAME.findall(source.sub(" ", text))} for text in texts]
    if names[0] != names[1] or not metrics_in(texts[0]) & metrics_in(texts[1]):
        return False
    return any(_differs(*figures) for figures in zip(_shares_and_counts(texts[0]), _shares_and_counts(texts[1])))


def _shares_and_counts(text: str) -> tuple[list[Figure], list[Figure]]:
    """Return the text's shares, if its percentages are shares, and its plain numbers."""
    figures = figures_in(text)
    shares = [f for f in figures if f.is_percent] if _SHARE.search(text) else []
    return shares, [f for f in figures if not f.is_percent]


def _differs(first: list[Figure], second: list[Figure]) -> bool:
    return bool(first and second) and not any(same_figure(a, b) for a in first for b in second)
