"""Compare two sides in code, from two checked figures that share metric, year and unit.

An LLM's own "A is higher than B" is never shown: it would need both figures to be checked,
and then code can do the comparing.
TODO (when the Hindi/Marathi work starts): add Hindi and Marathi comparison words.
"""

import re
from typing import Mapping, NamedTuple, Optional, Sequence

from research_agent.answer_models import Comparison, Statement
from research_agent.comparability import _SHARE, metrics_in
from research_agent.data_basis import ANNUAL_METRIC, covers_part_of_year, split_sentences
from research_agent.direction_check import _read
from research_agent.electric_wording import kind_in_sources
from research_agent.evidence_models import EvidenceItem
from research_agent.figures import Figure, figures_in, same_figure
from research_agent.indic_text import fold
from research_agent.query_requirements import query_requirements
from research_agent.year_scope import stated_years

Sides = tuple[str, str]

_COMPARATIVE = r"(?:higher|lower|larger|smaller|greater|bigger|more|less|fewer)"
_NAME = r"[A-Z][\w&-]*(?:\s+[A-Z][\w&-]*)*"
_THAN_NAME = re.compile(
    rf"\b(?:{_COMPARATIVE}\b(?:\s+[^\s.;]+){{0,8}}?\s+than|exceed(?:s|ed)|surpass(?:es|ed)|outsold|outpaced|ahead of)"
    rf"\s+(?:(?:that|those|the|of|in|for|by|from)\s+)*(?P<name>{_NAME})"
)
_PAIR = re.compile(
    rf"(?P<first>{_NAME})\s*,?\s+(?:or|and|versus|vs\.?)\s+(?:(?:in|the|by)\s+)*(?P<second>{_NAME})"
)
_FIRST_WORD = re.compile(r"^\s*(?:Which|Who|Whose|Did|Does|Do|Is|Are|Was|Were|Has|Have|Had|Between|In|By|For|The)\b\s*")
_ASKS_WHICH = re.compile(
    r"\b(?:higher|lower|larger|smaller|greater|bigger|highest|lowest|largest|smallest|biggest)\b"
    r"|\b(?:more|less|fewer)\b.*\bthan\b|^\s*(?:which|who)\b.*\b(?:more|most|less|least|fewer|fewest)\b",
    re.IGNORECASE,
)
_NOT_A_SIDE = re.compile(
    r"(?:EVs?|BEVs?|PHEVs?|GDP|PCs?|AI|CO2|[QH]\d|January|February|March|April|May|June|July|August|September"
    r"|October|November|December)(?:\s|$)"
)
_CURRENCY = re.compile(r"([$\u20ac\u00a3\u20b9]|\b(?:USD|EUR|GBP|INR|Rs\.?))\s*$")
_CHANGE_BY = re.compile(r"\bby\s+(?:about\s+|around\s+|nearly\s+|almost\s+)?$", re.IGNORECASE)
_ASKS_PERCENT = re.compile(r"\bshare\b|%|\bper\s?cent|\bgrowth\b|\brate\b|\binflation\b", re.IGNORECASE)
_COMPARISON_WORDS = set(
    "comparative comparison compare compared comparing between versus vs and or of the in for to with than higher lower "
    "market share sales data statistics figures".split()
)
_UNFIT = {"possible_conflict", "disputed_sub_query", "disputed_figure"}
_YEAR_IN_DOUBT = {"year_not_in_source", "wrong_period", "period_unknown"}
# Later entries mean that two figures came closer to a match, so they explain the failure best.
_REASONS = ("compare_unmatched", "compare_unit", "compare_metric", "compare_unclear", "compare_year")


class _Match(NamedTuple):
    first: Statement
    second: Statement
    figures: tuple[Figure, Figure]
    year: int
    kind: Optional[str]


def is_comparison(text: str) -> bool:
    """Return True for a claim that puts one named side above or below another."""
    return _claim_names(text) is not None


def claim_sides(text: str) -> Optional[Sides]:
    """Return the two sides of a comparison, or None when it is unclear which names they are."""
    names = _claim_names(text)
    return (names[0][0], names[1]) if names and len(names[0]) == 1 else None


def question_sides(question: str) -> tuple[str, ...]:
    """Return the two sides of a "which is higher" question, or () for any other question."""
    text = fold(question)
    if not _ASKS_WHICH.search(text):
        return ()
    text = _FIRST_WORD.sub("", text)
    for match in _PAIR.finditer(text):
        first, second = match.group("first", "second")
        if not _NOT_A_SIDE.match(first) and not _NOT_A_SIDE.match(second):
            return first, second
    return claim_sides(text) or ()


def _claim_names(text: str) -> Optional[tuple[list[str], str]]:
    """Return the names before "higher than", and the one after it."""
    plain = _FIRST_WORD.sub("", fold(text))
    match = _THAN_NAME.search(plain)
    if not match or _NOT_A_SIDE.match(match.group("name")):
        return None
    before = dict.fromkeys(n for n in re.findall(_NAME, plain[:match.start()]) if not _NOT_A_SIDE.match(n))
    before.pop(match.group("name"), None)
    return (list(before), match.group("name")) if before else None


def asks_same_comparison(sub_query: str, question: str, sides: Sequence[str]) -> bool:
    """Return True when a sub-query asks for the question's comparison and nothing more, such as a reason."""
    return (
        all(_names(sub_query, side) for side in sides)
        and not query_requirements(sub_query).needs_explanation
        and _words(sub_query) <= _words(question) | _COMPARISON_WORDS
    )


def _names(text: str, side: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(side)}(?!\w)", fold(text)) is not None


def figure_sentence(text: str, item: EvidenceItem) -> str:
    """Return the page's sentence closest to the text among those with its figures, or "".

    Another sentence can give the same number for something else, such as one country's share.
    """
    wanted, words = figures_in(text), _words(text)

    def closeness(sentence: str) -> tuple[int, int]:
        found = figures_in(sentence)
        return sum(any(same_figure(f, w) for f in found) for w in wanted), len(words & _words(sentence))

    best = max(split_sentences(f"{item.title}\n{item.content}"), key=closeness, default="")
    return best if closeness(best)[0] else ""


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", fold(text).casefold()))


def compare(
    sides: Sequence[str], statements: Sequence[Statement], items: Mapping[str, EvidenceItem], question: str
) -> Statement:
    """Return the comparison of the two sides, or a gap that says why there is none."""
    found = [
        [s for s in statements if _usable(s) and _names(s.text, side) and not _names(s.text, other)]
        for side, other in (sides, sides[::-1])
    ]
    missing = [side for side, own in zip(sides, found) if not own]
    if missing:
        return _gap("compare_missing", sides, missing)
    results = [_match(first, second, items, question) for first in found[0] for second in found[1]]
    matches = [result for result in results if isinstance(result, _Match)]
    if not matches:
        return _gap(max((r for r in results if isinstance(r, str)), key=_REASONS.index), sides)
    if len({_order(match) for match in matches}) > 1:
        return _gap("compare_conflict", sides)
    match = matches[0]
    pair = [(sides[0], match.figures[0], match.first), (sides[1], match.figures[1], match.second)]
    if _order(match) < 0:
        pair.reverse()
    reasons = [r for r in ("weak_sources", "secondhand") if any(r in s.reasons for _, _, s in pair)]
    return Statement(
        id="", label="comparison", text="", sub_query=question, reasons=reasons,
        metric_note="includes_plug_ins" if match.kind == "plug_in" else None,
        sources=list(dict.fromkeys(name for _, _, s in pair for name in s.sources)),
        evidence_ids=list(dict.fromkeys(eid for _, _, s in pair for eid in s.evidence_ids)),
        comparison=Comparison(
            names=[name for name, _, _ in pair], figures=[figure.text for _, figure, _ in pair],
            is_equal=_order(match) == 0, year=match.year, battery_only=match.kind == "battery",
        ),
    )


def _gap(reason: str, sides: Sequence[str], missing: Sequence[str] = ()) -> Statement:
    return Statement(
        id="", label="not_found", text="", sub_query=" / ".join(sides), reasons=[reason],
        compared=list(sides), missing_sides=list(missing),
    )


def _usable(statement: Statement) -> bool:
    return (
        statement.label in ("fact", "attributed", "hedged") and not statement.is_forecast
        and not _UNFIT & set(statement.reasons) and bool(figures_in(statement.text))
    )


def _order(match: _Match) -> int:
    first, second = match.figures
    return 0 if same_figure(first, second) else 1 if first.value > second.value else -1


def _match(first: Statement, second: Statement, items: Mapping[str, EvidenceItem], question: str) -> "_Match | str":
    """Pair one figure of each statement, or return why they cannot be paired."""
    texts = [fold(statement.text) for statement in (first, second)]
    groups = [
        {percent: [f for f in figures_in(text) if f.is_percent == percent and not f.from_words] for percent in (True, False)}
        for text in texts
    ]
    asks_percent = _ASKS_PERCENT.search(question) is not None
    shared = [percent for percent in (asks_percent, not asks_percent) if groups[0][percent] and groups[1][percent]]
    if not shared:
        return "compare_unit"
    percent = next((p for p in shared if len(groups[0][p]) == len(groups[1][p]) == 1), None)
    if percent is None:
        return "compare_unmatched"
    figures = groups[0][percent][0], groups[1][percent][0]
    before = [text[:figure.start] for text, figure in zip(texts, figures)]
    currencies = [match.group(1) if match else "" for match in map(_CURRENCY.search, before)]
    if currencies[0] != currencies[1]:
        return "compare_unit"

    sentences = [[figure_sentence(s.text, items[eid]) for eid in s.evidence_ids] for s in (first, second)]
    if any(_CHANGE_BY.search(text) for text in before) or not _same_metric(texts, sentences, percent):
        return "compare_metric"
    kinds = [kind_in_sources(text, own) for text, own in zip(texts, sentences)]
    if "unclear" in kinds:
        return "compare_unclear"
    if kinds[0] != kinds[1]:
        return "compare_metric"
    years = [stated_years(text) for text in texts]
    in_doubt = _YEAR_IN_DOUBT & {*first.reasons, *second.reasons}
    if in_doubt or years[0] != years[1] or len(years[0]) != 1 or any(map(covers_part_of_year, texts)):
        return "compare_year"
    return _Match(first, second, figures, next(iter(years[0])), kinds[0])


def _same_metric(texts: Sequence[str], sentences: Sequence[Sequence[str]], percent: bool) -> bool:
    if percent:
        shares = [_SHARE.search(text) is not None for text in texts]
        if shares[0] != shares[1] or (not shares[0] and any(("change", "down") in _read(text)[0] for text in texts)):
            return False
    counted = [metrics_in("\n".join([text, *own])) for text, own in zip(texts, sentences)]
    if any(counted):
        return bool(counted[0] & counted[1])
    words = [{word.casefold() for word in ANNUAL_METRIC.findall(text)} for text in texts]
    return bool(words[0]) and words[0] == words[1]
