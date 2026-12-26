"""Refinement queries built in code for gaps whose wording needs no LLM."""

import re
from typing import Optional, Sequence

from research_agent.data_basis import ANNUAL_METRIC, current_year, figure_year
from research_agent.evidence_models import EvidenceItem
from research_agent.indic_text import fold
from research_agent.organization_config import (
    ORGANIZATION_CATEGORIES,
    ORGANIZATION_DOMAINS,
    organization_owns_domain,
    organizations_named_in,
    remove_organization_names,
)
from research_agent.query_requirements import query_requirements
from research_agent.refinement_models import RefinementQuery, UnresolvedIssue

GAP_TYPES = ("forecast_only", "missing_organization", "misattributed_source")
_TITLE_PART = re.compile(r"\s+[|\u2013\u2014-]\s+|:\s+")
_MISATTRIBUTED_NAME = re.compile(r"comes from (.+?)(?:, | or names it)")  # see requirement_issues
_NO_FIGURE_YEAR = re.compile(r"full-year (\d{4}) figure")  # see requirement_issues
_MAX_TOPIC_CHARS = 150
# "Cars sold in 2024" is a phrase about the year, not an edition.
_NOT_AN_EDITION = re.compile(r"\b(?:in|for|by|of|to|from|since|until|during|and|vs)$", re.IGNORECASE)


def _next_edition(items: Sequence[EvidenceItem], year: int) -> Optional[str]:
    """Return the edition after "Some Outlook <year>" found in a title.

    This only words a search. The title's year is not taken as a publication date.
    """
    for item in items:
        for part in _TITLE_PART.split(item.title):
            match = re.fullmatch(rf"(\D{{4,80}}?)\s+{year}", part.strip())
            if match and not _NOT_AN_EDITION.search(match.group(1)):
                return f"{match.group(1)} {year + 1}"
    return None


def _publisher(items: Sequence[EvidenceItem]) -> Optional[str]:
    """Return the configured organization that owns one of the pages."""
    return next(
        (org for item in items for org in ORGANIZATION_DOMAINS if organization_owns_domain(org, item.domain)), None
    )


def _topic(sub_query: str) -> str:
    """Return the sub-query without organization names, cut at a word."""
    text = remove_organization_names(sub_query)
    return text if len(text) <= _MAX_TOPIC_CHARS else text[:_MAX_TOPIC_CHARS].rsplit(" ", 1)[0]


def _forecast_query(
    issue: UnresolvedIssue, items_by_id: dict[str, EvidenceItem], claim_texts: Sequence[str]
) -> str:
    """Look for the figure in the next year's publication: figures for a year appear after it ends."""
    year = int(issue.target.split(", ")[-1])
    metric = next((m.group().lower() for m in map(ANNUAL_METRIC.search, map(fold, claim_texts)) if m), "figures")
    cited = [items_by_id[eid] for eid in issue.evidence_ids if eid in items_by_id]
    domains = {item.domain for item in cited}
    edition = _next_edition([*cited, *(item for item in items_by_id.values() if item.domain in domains)], year)
    if edition:
        return f"{edition}, {year} actual {metric}"
    source = " ".join(filter(None, [_publisher(cited), f"{year + 1} report"]))
    return f"{source}, {year} actual {metric} {_topic(issue.sub_query)}"


def _organization_query(issue: UnresolvedIssue, organization: str, items: Sequence[EvidenceItem]) -> str:
    """Name the organization; for a past year's missing figure, also its next year's publication."""
    topic = _topic(issue.sub_query)
    no_figure = _NO_FIGURE_YEAR.search(issue.detail)
    year = int(no_figure.group(1)) if no_figure else figure_year(issue.sub_query)
    is_past_figure = (
        issue.type == "missing_organization" and year is not None and year < current_year()
        and not query_requirements(issue.sub_query).asks_forecast
    )
    if not no_figure and not is_past_figure:
        return f"{organization} {topic}"
    topic = re.sub(rf"\s*\b(?:(?:for|in)\s+)?{year}\b", "", topic).strip()
    topic = f"full-year {year} total {topic}"
    if not is_past_figure:
        return f"{organization} {topic}"
    owned = [item for item in items if organization_owns_domain(organization, item.domain)]
    return f"{organization} {_next_edition(owned, year) or f'{year + 1} report'}, {topic}"


def _organization_to_search(issue: UnresolvedIssue) -> Optional[str]:
    """Return the organization to look for; for a category, one the sub-query already names."""
    if issue.type == "misattributed_source":
        match = _MISATTRIBUTED_NAME.search(issue.detail)
        return match.group(1) if match else None
    category = ORGANIZATION_CATEGORIES.get(issue.target)
    if category is None:
        return issue.target
    hinted = [org for org in organizations_named_in(issue.sub_query) if org in category.members]
    return (hinted or category.members)[0]


def build_gap_queries(
    issues: Sequence[UnresolvedIssue],
    evidence_store: Sequence[EvidenceItem],
    claims_by_sub_query: dict[str, list[str]],
) -> list[RefinementQuery]:
    """Build one query per gap, in GAP_TYPES order, without duplicates."""
    items_by_id = {item.id: item for item in evidence_store}
    queries: dict[str, RefinementQuery] = {}
    for issue in sorted((i for i in issues if i.type in GAP_TYPES), key=lambda i: GAP_TYPES.index(i.type)):
        if issue.type == "forecast_only":
            text = _forecast_query(issue, items_by_id, claims_by_sub_query.get(issue.sub_query, []))
        else:
            organization = _organization_to_search(issue)
            if organization is None:
                continue
            text = _organization_query(issue, organization, evidence_store)
        queries.setdefault(text.casefold(), RefinementQuery(
            query=text,
            trigger=issue.type,
            target=issue.target,
            target_sub_query=issue.sub_query,
            strategy="find_primary_source",
            rationale=issue.detail,
        ))
    return list(queries.values())
