"""Find actual figures that a verifier report passed over in favour of a forecast.

The result is only a reason to ask the verifier again: it never becomes a claim, because a
matching sentence can still be about another region or a narrower group.
"""

from typing import Sequence

from research_agent.comparability import metrics_in
from research_agent.data_basis import (
    ANNUAL_METRIC,
    covers_part_of_year,
    gives_full_year_figure,
    is_forecast_item,
    is_past_forecast,
    split_sentences,
    states_actual,
)
from research_agent.evidence_models import Claim, EvidenceItem
from research_agent.figures import figures_in
from research_agent.indic_text import fold
from research_agent.organization_config import attributed_organizations, is_own_site
from research_agent.query_requirements import query_requirements
from research_agent.year_scope import stated_years


def find_missed_actuals(
    claims: Sequence[Claim],
    shown: Sequence[tuple[EvidenceItem, str]],
    raw_query: str,
) -> dict[str, list[str]]:
    """Return the shown pages that seem to state an organization's actual, by organization.

    ``claims`` must already have their data_basis corrected, and ``shown`` pairs each item with
    the text the verifier saw. Only an organization with a forecast and no actual is considered,
    and only its own pages.
    """
    needs = query_requirements(raw_query)
    year = needs.figure_year
    if year is None or needs.asks_forecast:
        return {}
    yearly = [claim for claim in claims if gives_full_year_figure(claim, year)]
    actuals = [claim for claim in yearly if claim.data_basis == "actual"]
    items = {item.id: item for item, _ in shown}
    missed: dict[str, list[str]] = {}
    for forecast in filter(is_past_forecast, yearly):
        for organization in attributed_organizations(forecast.claim):
            if organization in needs.organizations:
                has_actual = any(_is_actual_of(organization, claim, items) for claim in actuals)
            else:
                has_actual = bool(actuals)  # the user named nobody, so anyone's actual will do
            if has_actual:
                continue
            pages = [
                item.id for item, text in shown
                if is_own_site(organization, item.domain)
                and not is_forecast_item(item, year, forecast.claim)
                and any(_gives_actual(sentence, forecast.claim, year) for sentence in split_sentences(text))
            ]
            if pages:
                missed[organization] = list(dict.fromkeys([*missed.get(organization, []), *pages]))
    return missed


def _is_actual_of(organization: str, claim: Claim, items: dict[str, EvidenceItem]) -> bool:
    """Return True unless the claim only mentions the organization beside another one's actual."""
    named = attributed_organizations(claim.claim)
    return organization in named and (
        named == [organization]
        or any(eid in items and is_own_site(organization, items[eid].domain) for eid in claim.supporting_ids)
    )


def _measures(text: str) -> set[str]:
    return metrics_in(text) | {word.casefold() for word in ANNUAL_METRIC.findall(fold(text))}


def _gives_actual(sentence: str, forecast: str, year: int) -> bool:
    """Return True for a past-tense full-year sentence with the forecast's measure and kind of figure."""
    kinds = {figure.is_percent for figure in figures_in(forecast)}
    return (
        stated_years(sentence) == {year}
        and states_actual(sentence)
        and not covers_part_of_year(sentence)
        and bool(_measures(sentence) & _measures(forecast))
        and any(figure.is_percent in kinds for figure in figures_in(sentence))
    )
