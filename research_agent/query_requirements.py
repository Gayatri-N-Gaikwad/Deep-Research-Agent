"""What a user's own query requires of a report, and which of those requirements are open.

Only the raw query counts: organizations the planner adds to sub-queries are search hints.
"""

from functools import lru_cache
import re
from typing import NamedTuple, Optional, Sequence

from research_agent.data_basis import (
    claim_years,
    closes_forecast_gap,
    figure_year,
    gives_full_year_figure,
    is_past_forecast,
)
from research_agent.data_basis import split_sentences
from research_agent.evidence_models import Claim, VerificationReport
from research_agent.indic_text import DEVANAGARI, fold
from research_agent.measures import kinds_asked, kinds_given
from research_agent.organization_config import (
    ORGANIZATION_CATEGORIES,
    categories_named_in,
    organizations_named_in,
    text_names_organization,
)
from research_agent.refinement_models import UnresolvedIssue

_START = rf"(?<![\w{DEVANAGARI}])"
# "के कारण" means "due to", so it does not ask for a reason.
_NEEDS_EXPLANATION = re.compile(fold(
    r"\bwhy\b|\bexplain\w*\b|\breasons?\b|\bwhat accounts for\b|\bky[uo]n\b"
    r"|\bhow\b(?! (?:much|many|often|far)\b)[^?.]{0,80}\b(?:differ|diverg|var(?:y|ies|ied)\b)"
    r"|\bdisagree|\bdiscrepanc"
    rf"|{_START}(?:क्यों|वजह|(?<!के )कारण|का (?:वेगळ|भिन्न|फरक)|का आहेत?(?![{DEVANAGARI}]))"
), re.IGNORECASE)
_ASKS_FORECAST = re.compile(fold(
    r"\bforecast|\bprojected\b|\bprojections?\b|\bpredict|\bexpected\b"
    rf"|{_START}(?:पूर्वानुमान|अनुमानित|अंदाज|भाकीत|भविष्यवाणी)"
), re.IGNORECASE)


class QueryRequirements(NamedTuple):
    organizations: tuple[str, ...]
    categories: tuple[str, ...]
    needs_explanation: bool
    asks_forecast: bool
    figure_year: Optional[int]  # set when the question asks for one full year's figures


@lru_cache(maxsize=256)
def query_requirements(raw_query: str) -> QueryRequirements:
    text = fold(raw_query)
    return QueryRequirements(
        organizations=tuple(organizations_named_in(text)),
        categories=tuple(categories_named_in(text)),
        needs_explanation=_NEEDS_EXPLANATION.search(text) is not None,
        asks_forecast=_ASKS_FORECAST.search(text) is not None,
        figure_year=figure_year(raw_query),
    )


def forecast_only_years(claims: Sequence[Claim]) -> set[int]:
    """Return past years that the claims cover with a forecast but with no other figure.

    A claim that only borrows the question's year closes the gap only as a labelled actual figure.
    """
    forecast: set[int] = set()
    other: set[int] = set()
    for claim in claims:
        if is_past_forecast(claim):
            forecast |= claim_years(claim)
        elif closes_forecast_gap(claim):
            other |= claim_years(claim)
    return forecast - other


def has_forecast_gap(claims: Sequence[Claim], raw_query: str) -> bool:
    """Return True when a sub-query has only forecasts for a past year and the user wanted actuals."""
    return not query_requirements(raw_query).asks_forecast and any(
        forecast_only_years([claim for claim in claims if claim.sub_query == sub_query])
        for sub_query in {claim.sub_query for claim in claims}
    )


def _present_organizations(claims: Sequence[Claim]) -> set[str]:
    """Organizations with a claim from their own site or an attributed secondhand report."""
    return {
        organization
        for claim in claims
        for organization, support in claim.organization_support.items()
        if support != "misattributed"
    }


def _figure_claims(claims: Sequence[Claim], needs: QueryRequirements) -> list[Claim]:
    """Return the claims that may give the figures asked for: for one full year, only its actual ones."""
    if not needs.figure_year:
        return list(claims)
    return [
        claim for claim in claims
        if gives_full_year_figure(claim, needs.figure_year) and (needs.asks_forecast or not is_past_forecast(claim))
    ]


def missing_measures(claims: Sequence[Claim], raw_query: str) -> dict[str, list[str]]:
    """Return, by organization, the figures a sentence of the question asks of it but no claim gives.

    A share of the European market does not answer for a global total. The values are the reason
    codes that word the gap.
    """
    usable = _figure_claims(claims, query_requirements(raw_query))
    missing: dict[str, list[str]] = {}
    for sentence in split_sentences(raw_query):
        for organization in organizations_named_in(sentence):
            given = set().union(*(kinds_given(c.claim) for c in usable if organization in _present_organizations([c])))
            for kind in sorted(kinds_asked(sentence) - given):
                missing.setdefault(organization, []).append(f"missing_{kind}")
    return {organization: list(dict.fromkeys(codes)) for organization, codes in missing.items()}


def _sub_query_naming(organizations: Sequence[str], sub_queries: Sequence[str]) -> str:
    """Return the first sub-query that names one of the organizations, else the first one."""
    return next(
        (sq for sq in sub_queries if set(organizations_named_in(sq)) & set(organizations)), sub_queries[0]
    )


def requirement_issues(
    report: VerificationReport,
    raw_query: str,
    sub_queries: Sequence[str],
    blocking_only: bool = False,
) -> list[UnresolvedIssue]:
    """List the requirements the report leaves open.

    All of them block "sufficient" except a misattributed claim about an organization the
    user did not name, which is left out when ``blocking_only`` is set.
    """
    if not sub_queries:
        return []
    needs = query_requirements(raw_query)
    present = _present_organizations(report.claims)
    with_figure = _present_organizations(_figure_claims(report.claims, needs))
    missing = missing_measures(report.claims, raw_query)
    no_figure = f"No actual full-year {needs.figure_year} figure"
    issues: list[UnresolvedIssue] = []

    for organization in needs.organizations:
        if organization not in with_figure:
            issues.append(UnresolvedIssue(
                type="missing_organization",
                sub_query=_sub_query_naming([organization], sub_queries),
                target=organization,
                detail=(
                    f"{no_figure} from {organization} was found." if organization in present
                    else f"No claim comes from {organization} or reports what it says."
                ),
            ))
        elif organization in missing:
            wanted = " or ".join(code.removeprefix("missing_").replace("_", " ") for code in missing[organization])
            issues.append(UnresolvedIssue(
                type="missing_organization",
                sub_query=_sub_query_naming([organization], sub_queries),
                target=organization,
                detail=f"{no_figure if needs.figure_year else 'No figure'} from {organization} was found for its {wanted}.",
            ))
    for category in needs.categories:
        members = ORGANIZATION_CATEGORIES[category].members
        if not with_figure & set(members):
            issues.append(UnresolvedIssue(
                type="missing_organization",
                sub_query=_sub_query_naming(members, sub_queries),
                target=category,
                detail=(
                    f"{no_figure} was found from any of: {', '.join(members)}." if present & set(members)
                    else f"No claim represents any of: {', '.join(members)}."
                ),
            ))

    for claim in report.claims:
        wrong = [org for org, support in claim.organization_support.items() if support == "misattributed"]
        if blocking_only:
            wrong = [org for org in wrong if text_names_organization(raw_query, org)]
        if wrong:
            issues.append(UnresolvedIssue(
                type="misattributed_source",
                sub_query=claim.sub_query,
                target=claim.claim,
                detail=f"No cited source comes from {', '.join(wrong)} or names it beside the claim's figure.",
                evidence_ids=list(claim.supporting_ids),
            ))

    if not needs.asks_forecast:
        for sub_query in dict.fromkeys(claim.sub_query for claim in report.claims):
            claims = [claim for claim in report.claims if claim.sub_query == sub_query]
            years = forecast_only_years(claims)
            if years:
                issues.append(UnresolvedIssue(
                    type="forecast_only",
                    sub_query=sub_query,
                    target=", ".join(map(str, sorted(years))),
                    detail="No claim gives an actual figure for a year that has ended, only forecasts.",
                    evidence_ids=list(dict.fromkeys(
                        eid for claim in claims if is_past_forecast(claim) for eid in claim.supporting_ids
                    )),
                ))

    if needs.needs_explanation and not any(claim.answer_type == "explanation" for claim in report.claims):
        issues.append(UnresolvedIssue(
            type="unanswered_part",
            sub_query=next((sq for sq in sub_queries if query_requirements(sq).needs_explanation), sub_queries[-1]),
            target=raw_query,
            detail="The question asks for a reason, but no claim explains it for the period asked about.",
        ))
    return issues
