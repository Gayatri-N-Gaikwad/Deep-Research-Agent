"""Check that a claim giving a reason rests on passages that really are on its cited pages.

Code can show that a passage exists, which organization it is about, and that one passage
states a cause for the measure the question is about. Whether it is the same cause as the
claim's is still the verifier's judgement.
TODO (when the Hindi/Marathi work starts): add Hindi and Marathi reason words.
"""

import re
from typing import Literal, Sequence
import unicodedata

from research_agent.comparability import METRIC_WORDS
from research_agent.comparison import is_comparison
from research_agent.data_basis import publication_date, split_sentences
from research_agent.evidence_models import Claim, EvidenceItem, Quote
from research_agent.indic_text import fold
from research_agent.measures import kinds_asked, kinds_in
from research_agent.organization_config import (
    is_own_site,
    names_credited_in,
    organizations_named_in,
    text_names_organization,
)
from research_agent.query_requirements import query_requirements
from research_agent.year_scope import data_years

MIN_QUOTE_WORDS = 4
_REASON = re.compile(
    r"\bbecause\b|\bowing to\b|\bas a result of\b|\bstem(?:s|med|ming)?\s+from\b|\barises?\s+from\b"
    r"|\b(?:caused|explained|driven)\s+by\b|\battribut(?:ed|able)\s+to\b|\blead(?:s|ing)?\s+to\b"
    r"|\bdue\s+to\b(?!\s+(?:be|reach|rise|fall|grow|exceed|hit|increase|decrease)\b)",
    re.IGNORECASE,
)
# In a quote: words after which the effect comes, and those that the effect comes before.
_EFFECT_AFTER = re.compile(r"\b(?:lead(?:s|ing)?|led)\s+to\b|\bresult(?:s|ed|ing)?\s+in\b", re.IGNORECASE)
_EFFECT_BEFORE = re.compile(
    rf"{_REASON.pattern}|\bresult(?:s|ed|ing)?\s+from\b|\bby\s+the\s+fact\s+that\b|\breflects?\b", re.IGNORECASE
)
_DENIED = re.compile(r"\b(?:not|never|cannot)\b(?:\s+\w+){0,2}\s*$|n['\u2019]t\b(?:\s+\w+){0,2}\s*$", re.IGNORECASE)
_DOUBTED = re.compile(
    r"\b(?:may|might|could|used\s+to)\s+(?:be|have)\b|\b(?:perhaps|possibly|probably|no\s+longer|unclear)\b", re.IGNORECASE
)
_DIFFERENCE_ASKED = re.compile(r"differ|discrepan|disagree|diverg|\bvar(?:y|ies)\b", re.IGNORECASE)
_DIFFERENCE = re.compile(
    rf"{_DIFFERENCE_ASKED.pattern}|\bgaps?\b|mismatch|\b(?:higher|lower|larger|smaller|bigger|greater|more|less|fewer|above"
    r"|below)\b|\bexceeds?\b|\b(?:over|under)stat", re.IGNORECASE,
)
_MEASURES = {name: re.compile(rf"\b(?:{words})\b", re.IGNORECASE) for name, words in {
    **METRIC_WORDS, "prices": "prices?", "inflation": "inflation|consumer prices", "revenue": "revenues?",
    "capacity": "capacity", "exports": "exports?", "imports": "imports?", "demand": "demand",
}.items()}
_SAYS = re.compile(
    r"([A-Z][\w&.-]*(?:\s+[A-Z][\w&.-]*)*)(?:'s(?:\s+\w+){1,2})?\s+(?:has\s+|have\s+)?"
    r"(?:sa(?:y|ys|id)|reports?|reported|states?|stated|explains?|explained|notes?|noted|indicates?|indicated|attributes?|attributed)\b"
)
_CUT = re.compile(r"\[?\s*(?:\.{3,}|\u2026)\s*\]?")  # the search result left text out here
_MINUS = re.compile(r"(?<![^\s(])[-\u2010-\u2013](?=\d)")


def gives_reason_text(text: str) -> bool:
    """Return True when a sentence is worded as a reason."""
    return _REASON.search(text) is not None


def gives_reason(claim: Claim, question: str = "") -> bool:
    """Return True for an explanation, or any claim worded as one whatever its label says.

    "A is higher than B" is no reason, even when it is labelled as one, unless the question asks why.
    """
    if gives_reason_text(claim.claim):
        return True
    return claim.answer_type == "explanation" and (
        query_requirements(question).needs_explanation or not is_comparison(claim.claim)
    )


def _effect_of_cause(sentence: str) -> str:
    """Return what a sentence gives a cause for, or "" when it states none, or denies or doubts it."""
    text = fold(sentence)
    after = _EFFECT_AFTER.search(text)
    cue = after or _EFFECT_BEFORE.search(text)
    if cue is None or _DENIED.search(text[:cue.start()]) or _DOUBTED.search(text):
        return ""
    effect = text[cue.end():] if after else text[:cue.start()]
    return effect if effect.strip() else text  # "Because of X, totals differ"


def cause_for_question(quote: str, question: str) -> bool:
    """Return True when a sentence of the passage states a cause for the measure the question is about.

    When the question asks why two reports differ, the passage must explain a difference, and one
    in another kind of figure does not count: why sales grew does not say why two totals differ.
    A passage that names no measure, such as "the trackers differ because", is accepted.
    """
    return any(_explains(effect, question) for effect in map(_effect_of_cause, split_sentences(quote)) if effect)


def _explains(effect: str, question: str) -> bool:
    asking = [s for s in split_sentences(question) if query_requirements(s).needs_explanation] or [question]
    asked_text = " ".join(asking)
    asked, given = ({name for name, words in _MEASURES.items() if words.search(fold(t))} for t in (asked_text, effect))
    if not _DIFFERENCE_ASKED.search(asked_text):
        return bool(asked & given) or not asked
    kinds = {kind.removeprefix("global_") for kind in kinds_asked(asked_text)}
    return (
        _DIFFERENCE.search(effect) is not None
        and (bool(asked & given) or not asked or not given)
        and (not kinds or not kinds_in(effect) or bool(kinds & kinds_in(effect)))
    )


def names_giving_reason(text: str) -> list[str]:
    """Return every name that the text presents as saying something, such as "IDC says ..."."""
    normalized = fold(text).replace("\u2019", "'")
    credited = [*names_credited_in(normalized), *(match.group(1) for match in _SAYS.finditer(normalized))]
    return list(dict.fromkeys(name for found in credited for name in organizations_named_in(found) or [found]))


def cause_ids(claim: Claim) -> list[str]:
    """Return the cited pages whose quoted passage states a cause."""
    return list(dict.fromkeys(quote.evidence_id for quote in claim.quotes if any(map(_effect_of_cause, split_sentences(quote.text)))))


def reason_problem(claim: Claim, quotes: Sequence[Quote], items_by_id: dict[str, EvidenceItem], question: str) -> str:
    """Return why the quotes do not carry the claim's reason, or "" when they do."""
    causes = [quote for quote in quotes if cause_for_question(quote.text, question)]
    if not causes:
        return "no quoted sentence states a cause for what the question compares"
    for name in names_giving_reason(claim.claim):
        if not any(
            is_own_site(name, items_by_id[quote.evidence_id].domain) or name in names_giving_reason(quote.text)
            for quote in causes
        ):
            return f"no quote shows that {name} gave it"
    return ""


def _plain(text: str) -> str:
    """Reduce every run of spaces and punctuation to one space; nothing else changes."""
    text = _MINUS.sub("\u2212", text)
    return " ".join("".join(
        " " if unicodedata.category(char)[0] in "PZC" and char != "%" else char for char in text
    ).split())


def is_on_page(quote: str, page: str) -> bool:
    """Return True when the page has the quote word for word, without a cut in between."""
    wanted = _plain(quote)
    return len(wanted.split()) >= MIN_QUOTE_WORDS and any(
        f" {wanted} " in f" {_plain(part)} " for part in _CUT.split(page)
    )


def _is_about(organization: str, quote: Quote, domain: str) -> bool:
    """Return True when the quote names the organization, or is on its site and names no other."""
    return text_names_organization(quote.text, organization) or (
        is_own_site(organization, domain) and not organizations_named_in(quote.text)
    )


def verified_quotes(
    claim: Claim,
    items_by_id: dict[str, EvidenceItem],
    pages: dict[str, str],
    organizations: Sequence[str],
) -> list[Quote]:
    """Return the usable quotes, or none unless every organization has one.

    ``pages`` holds the text shown to the verifier. Without organizations one real quote is enough.
    """
    real = [
        quote for quote in claim.quotes
        if quote.evidence_id in claim.supporting_ids and is_on_page(quote.text, pages[quote.evidence_id])
    ]
    return _covering(real, items_by_id, organizations)


def _covering(
    quotes: Sequence[Quote],
    items_by_id: dict[str, EvidenceItem],
    organizations: Sequence[str],
) -> list[Quote]:
    """Return the quotes about the organizations, or none unless every organization has one."""
    if not organizations:
        return list(quotes)
    about = {
        name: [quote for quote in quotes if _is_about(name, quote, items_by_id[quote.evidence_id].domain)]
        for name in organizations
    }
    if not all(about.values()):
        return []
    return [quote for quote in quotes if any(quote in found for found in about.values())]


def quote_period(quote: Quote, item: EvidenceItem, years: set[int]) -> Literal["asked", "other", "unknown"]:
    """Say whether a passage is about the years asked about, by its own years or else its page's.

    A page that also covers a later year does not show which year the passage means.
    """
    if not years:
        return "asked"
    passage_years = data_years(quote.text)
    if passage_years:
        return "asked" if passage_years & years else "other"
    page_years = data_years(f"{item.title}\n{item.content}")
    if page_years:
        if not page_years & years:
            return "other"
        return "asked" if max(page_years) <= max(years) else "unknown"
    published = publication_date(item)
    return "other" if published and published.year < min(years) else "unknown"


def quotes_for_period(
    quotes: Sequence[Quote],
    items_by_id: dict[str, EvidenceItem],
    organizations: Sequence[str],
    years: set[int],
) -> tuple[list[Quote], bool]:
    """Return the quotes that may support the reason, and whether they are shown to fit the years.

    Quotes about another year never count. Those of unknown period are used only when the
    others do not cover every organization.
    """
    periods = [(quote, quote_period(quote, items_by_id[quote.evidence_id], years)) for quote in quotes]
    fitting = _covering([quote for quote, period in periods if period == "asked"], items_by_id, organizations)
    if fitting:
        return fitting, True
    return _covering([quote for quote, period in periods if period != "other"], items_by_id, organizations), False
