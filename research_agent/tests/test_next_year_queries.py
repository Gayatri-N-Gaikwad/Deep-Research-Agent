"""Offline tests: figures for a past year are looked for in the next year's publications."""

import json
from pathlib import Path

import pytest

from research_agent import data_basis, refinement_config
from research_agent.evidence_models import EvidenceItem
from research_agent.gap_queries import build_gap_queries
from research_agent.refinement_models import RefinementPlan, UnresolvedIssue
from research_agent.tests.test_stage7_signoff import _claim, _gate, _item, _plan

RUN = json.loads(
    (Path(__file__).parent / "fixtures" / "live_runs" / "iea_rho_motion_2024.json").read_text(encoding="utf-8")
)
STORE = [EvidenceItem(**item, normalized_url=item["url"], retrieved_at="now") for item in RUN["evidence"]]
IEA_SQ = RUN["sub_queries"][0]


@pytest.fixture(autouse=True)
def _fixed_year(monkeypatch):
    monkeypatch.setattr("research_agent.gap_queries.current_year", lambda: 2026)
    monkeypatch.setattr(data_basis, "current_year", lambda: 2026)


def _query(kind, sub_query, target, detail="", ids=(), store=STORE, claims=()):
    issue = UnresolvedIssue(type=kind, sub_query=sub_query, target=target, detail=detail, evidence_ids=list(ids))
    query, = build_gap_queries([issue], store, {sub_query: list(claims)})
    return query.query


def _no_figure(organization, year=2024):
    return f"No actual full-year {year} figure from {organization} was found."


def test_live_run_asks_for_the_2025_edition_whichever_iea_page_was_cited():
    """The cited news page has no edition in its title, but another stored IEA page does."""
    claim = "The IEA expects sales of 17 million in 2024"
    assert _query("forecast_only", IEA_SQ, "2024", ids=["E12"], claims=[claim]) == "Global EV Outlook 2025, 2024 actual sales"
    text = _query("missing_organization", IEA_SQ, "IEA", _no_figure("IEA"))
    assert text.startswith("IEA Global EV Outlook 2025, full-year 2024 total ")


@pytest.mark.parametrize(("organization", "sub_query", "expected"), [
    ("IDC", "IDC global smartphone shipments in 2023", "IDC 2024 report, full-year 2023 total global smartphone shipments"),
    ("World Bank", "World Bank India GDP growth for 2023", "World Bank 2024 report, full-year 2023 total India GDP growth"),
    ("Gartner", "PC shipments in 2023", "Gartner 2024 report, full-year 2023 total PC shipments"),
])
def test_any_publisher_is_searched_with_the_next_year(organization, sub_query, expected):
    assert _query("missing_organization", sub_query, organization, _no_figure(organization, 2023), store=[]) == expected
    assert _query("missing_organization", sub_query, organization, f"No claim comes from {organization}.", store=[]) == expected


def test_forecast_gap_without_an_edition_names_the_publisher_and_the_next_year():
    store = [_item(1, "imf.org", "Growth is projected to reach 7% in 2023.", "IMF note")]
    text = _query("forecast_only", "India growth", "2023", ids=["E1"], store=store, claims=["The IMF projected 7% growth in 2023"])
    assert text == "IMF 2024 report, 2023 actual growth India growth"


@pytest.mark.parametrize(("sub_query", "detail"), [
    ("IDC smartphone shipments in 2026", _no_figure("IDC", 2026)),       # the year has not ended
    ("IDC smartphone shipments in 2027", _no_figure("IDC", 2027)),
    ("IDC forecast of smartphone shipments for 2023", _no_figure("IDC", 2023)),  # a forecast is wanted
    ("IDC smartphone shipments", "No claim comes from IDC."),            # no year
    ("IDC shipments from 2022 to 2023", "No claim comes from IDC."),     # no single year
    ("How does IDC define a smartphone in 2023?", "No claim comes from IDC."),  # no figure asked for
])
def test_other_questions_do_not_get_the_next_year(sub_query, detail):
    text = _query("missing_organization", sub_query, "IDC", detail, store=[])
    assert " report, " not in text and "2028" not in text and "2024" not in text


def test_a_year_with_an_actual_figure_gets_no_such_query():
    sub_query = "IDC smartphone shipments in 2023"
    store = [_item(1, "idc.com", "IDC counted 1.17 billion smartphone shipments in 2023.", sub_queries=[sub_query])]
    claim = _claim("IDC counted 1.17 billion smartphone shipments in 2023", sub_query, data_basis="actual", answer_type="figure")
    out = _gate([claim], store, raw_query=sub_query, sub_queries=(sub_query,))
    assert not any(issue.type in ("missing_organization", "forecast_only") for issue in out["unresolved_issues"])


def test_the_query_cap_is_unchanged():
    raw = "Compare 2023 smartphone shipments from IDC, Counterpoint Research, IEA, IMF and OECD"
    store = [_item(1, "a.com", "Shipments rose.", sub_queries=[raw])]
    gate = _gate([_claim("Shipments rose", raw)], store, raw_query=raw, sub_queries=(raw,))
    plan = _plan(gate, RefinementPlan(queries=[]))[0]["refinement_plan"]
    assert 1 <= len(plan) <= refinement_config.MAX_REFINEMENT_QUERIES
    assert all(" 2024 report, full-year 2023 total " in query.query for query in plan)


@pytest.mark.parametrize("title", ["Cars sold in 2023", "Outlook for 2023", "What changed by 2023"])
def test_a_phrase_about_the_year_is_not_taken_for_an_edition(title):
    store = [_item(1, "idc.com", "text", title)]
    text = _query("missing_organization", "IDC shipments in 2023", "IDC", _no_figure("IDC", 2023), store=store)
    assert text == "IDC 2024 report, full-year 2023 total shipments"
