"""Check that a claim giving a reason rests on passages that really are on its cited pages.

Code can show that a passage exists and which organization it is about. Whether it truly
supports the reason is still the verifier's judgement.
TODO (when the Hindi/Marathi work starts): add Hindi and Marathi reason words.
"""

import re
from typing import Literal, Sequence
import unicodedata

from research_agent.data_basis import publication_date
from research_agent.evidence_models import Claim, EvidenceItem, Quote
from research_agent.organization_config import is_own_site, organizations_named_in, text_names_organization
from research_agent.year_scope import data_years

MIN_QUOTE_WORDS = 4
_REASON = re.compile(
    r"\bbecause\b|\bowing to\b|\bas a result of\b|\bstem(?:s|med|ming)?\s+from\b|\barises?\s+from\b"
    r"|\b(?:caused|explained|driven)\s+by\b|\battribut(?:ed|able)\s+to\b|\blead(?:s|ing)?\s+to\b"
    r"|\bdue\s+to\b(?!\s+(?:be|reach|rise|fall|grow|exceed|hit|increase|decrease)\b)",
    re.IGNORECASE,
)
_CUT = re.compile(r"\[?\s*(?:\.{3,}|\u2026)\s*\]?")  # the search result left text out here
_MINUS = re.compile(r"(?<![^\s(])[-\u2010-\u2013](?=\d)")


def gives_reason(claim: Claim) -> bool:
    """Return True for an explanation, or any claim worded as one whatever its label says."""
    return claim.answer_type == "explanation" or _REASON.search(claim.claim) is not None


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
