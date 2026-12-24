"""Refinement queries built in code for gaps whose wording needs no LLM."""

import re
from typing import Optional, Sequence

from research_agent.data_basis import ANNUAL_METRIC
from research_agent.evidence_models import EvidenceItem
from research_agent.indic_text import fold
from research_agent.organization_config import (
    ORGANIZATION_CATEGORIES,
    organizations_named_in,
    remove_organization_names,
)
from research_agent.refinement_models import RefinementQuery, UnresolvedIssue

GAP_TYPES = ("forecast_only", "missing_organization", "misattributed_source")
_TITLE_PART = re.compile(r"\s+[|\u2013\u2014-]\s+|:\s+")
_MISATTRIBUTED_NAME = re.compile(r"comes from (.+?)(?:, | or names it)")  # see requirement_issues
_NO_FIGURE_YEAR = re.compile(r"full-year (\d{4}) figure")  # see requirement_issues
_MAX_TOPIC_CHARS = 150


def _next_edition(items: Sequence[EvidenceItem], year: int) -> Optional[str]:
    """Return the edition after "Some Outlook <year>" found in a title.

    This only words a search. The title's year is not taken as a publication date.
    """
    for item in items:
        for part in _TITLE_PART.split(item.title):
            match = re.fullmatch(rf"(\D{{4,80}}?)\s+{year}", part.strip())
            if match:
                return f"{match.group(1)} {year + 1}"
    return None


def _topic(sub_query: str) -> str:
    """Return the sub-query without organization names, cut at a word."""
    text = remove_organization_names(sub_query)
    return text if len(text) <= _MAX_TOPIC_CHARS else text[:_MAX_TOPIC_CHARS].rsplit(" ", 1)[0]


def _forecast_query(
    issue: UnresolvedIssue, items_by_id: dict[str, EvidenceItem], claim_texts: Sequence[str]
) -> str:
    year = int(issue.target.split(", ")[-1])
    metric = next((m.group().lower() for m in map(ANNUAL_METRIC.search, map(fold, claim_texts)) if m), "figures")
    edition = _next_edition([items_by_id[eid] for eid in issue.evidence_ids if eid in items_by_id], year)
    if edition:
        return f"{edition}, {year} actual {metric}"
    return f"{year} actual {metric} {_topic(issue.sub_query)}"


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
            topic = _topic(issue.sub_query)
            no_figure = _NO_FIGURE_YEAR.search(issue.detail)
            if no_figure:
                year = no_figure.group(1)
                topic = re.sub(rf"\s*\b(?:(?:for|in)\s+)?{year}\b", "", topic).strip()
                topic = f"full-year {year} total {topic}"
            text = f"{organization} {topic}"
        queries.setdefault(text.casefold(), RefinementQuery(
            query=text,
            trigger=issue.type,
            target=issue.target,
            target_sub_query=issue.sub_query,
            strategy="find_primary_source",
            rationale=issue.detail,
        ))
    return list(queries.values())
