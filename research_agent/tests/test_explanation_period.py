"""Offline tests: an explanation must be about the asked year; the live cases are the saved probe responses."""

import json
from pathlib import Path

import pytest

from research_agent import refinement_config
from research_agent.answer_template import render_answer, template_draft
from research_agent.evidence_models import Claim, EvidenceItem, Quote, VerificationReport
from research_agent.explanation_quotes import quote_period
from research_agent.nodes.cross_verification import cross_verification
from research_agent.nodes.sufficiency_check import sufficiency_check
from research_agent.statement_policy import build_statement_plan
from research_agent.tests.test_stage7_signoff import _LLM, _state
from scripts.probe_verifier_quotes import build_cases

PROBE = Path(__file__).parent / "fixtures" / "probe_outputs" / "verifier_quotes_probe_20261226-220455.json"
CASES = {case.name: case for case in build_cases()}
RUNS = {(run["case"], run["provider"]): run for run in json.loads(PROBE.read_text(encoding="utf-8"))["runs"]}
QUOTE = "IDC includes Chromebook shipments and Gartner excludes them"
NOTE = "we could not confirm this applies to 2024"


@pytest.fixture(autouse=True)
def _show_the_pages_the_models_saw(monkeypatch):
    """The saved calls had whole pages, so today's smaller prompt budget must not cut them here."""
    monkeypatch.setattr(refinement_config, "VERIFIER_PROMPT_TOKEN_BUDGET", 10_000)


def _replay(case_name, provider):
    case = CASES[case_name]
    report = VerificationReport(**RUNS[case_name, provider]["report"])
    state = _state(case.items, case.raw_query, case.sub_queries, iteration_count=1)
    state = cross_verification(state, llm=_LLM(report, report), selected_items=case.items, pinned_ids=case.pinned_ids)
    return sufficiency_check(state, clock=lambda: 0.0)


def _answer(state):
    plan = build_statement_plan(state)
    return plan, render_answer(plan, template_draft(plan, "en"), "en")


def _period(content, quote=QUOTE, title="PC market", published="", years=frozenset({2024})):
    item = EvidenceItem(
        id="E1", url="https://a.com/1", normalized_url="https://a.com/1", domain="a.com", title=title,
        content=content, rank=1, retrieved_at="now", published_date=published,
    )
    return quote_period(Quote(evidence_id="E1", text=quote), item, set(years))


@pytest.mark.parametrize(("content", "extra", "expected"), [
    (f"In 2024 totals differed. {QUOTE}.", {}, "asked"),
    (f"In 2024, up from 2023, totals differed. {QUOTE}.", {}, "asked"),
    ("Page about 2019.", {"quote": f"In 2024 {QUOTE}"}, "asked"),
    ("Page about 2024.", {"quote": f"In 2019 {QUOTE}"}, "other"),  # the passage decides over the page
    (f"In 2025 totals differed. {QUOTE}.", {"title": "PC statistics 2026"}, "other"),
    (f"{QUOTE}.", {"published": "2018-01-12"}, "other"),
    (f"{QUOTE}.", {}, "unknown"),
    (f"{QUOTE}.", {"published": "2025-01-12"}, "unknown"),
    (f"Totals for 2024 and 2026. {QUOTE}.", {}, "unknown"),  # which of the two years?
    (f"{QUOTE}.", {"years": frozenset()}, "asked"),  # the question names no year
])
def test_period_of_a_quoted_passage(content, extra, expected):
    assert _period(content, **extra) == expected


def test_the_live_2025_explanation_is_dropped():
    state = _replay("pc", "gemini")
    plan, answer = _answer(state)
    assert "E5" not in answer and "workstations" not in answer
    assert any(w.startswith("reason dropped, E5 is about 2025, 2026, not 2024: ") for w in state["verification_report"].warnings)
    assert "We could not confirm an explanation for the difference." in answer


def test_the_live_explanation_that_only_could_be_true_is_dropped():
    """The page says the difference "could be explained by" Chromebooks; the claim said that it is."""
    state = _replay("pc", "groq")
    _, answer = _answer(state)
    assert "E19" not in answer
    assert any("no quoted sentence states a cause" in w and "Chromebook" in w for w in state["verification_report"].warnings)
    assert "We could not confirm an explanation for the difference." in answer


def test_an_undated_explanation_is_kept_with_a_note_but_does_not_answer_the_question():
    case = CASES["pc"]
    quote = "The shipment figures of IDC and Gartner differ because IDC includes Chromebooks"
    page = EvidenceItem(
        id="E1", url="https://a.com/1", normalized_url="https://a.com/1", domain="a.com", title="PC market",
        content=f"{quote}.", rank=1, retrieved_at="now",
    )
    report = VerificationReport(claims=[Claim(
        claim=f"{quote}.", sub_query=case.sub_queries[0], supporting_ids=["E1"], status="single_source", note="",
        answer_type="explanation", quotes=[Quote(evidence_id="E1", text=quote)],
    )], overall_reliability="medium", summary="")
    state = _state([page], case.raw_query, case.sub_queries, iteration_count=1)
    state = sufficiency_check(
        cross_verification(state, llm=_LLM(report, report), selected_items=[page]), clock=lambda: 0.0
    )
    plan, answer = _answer(state)
    statement = next(s for s in plan.statements if s.evidence_ids == ["E1"])
    assert statement.label == "hedged" and "period_unknown" in statement.reasons
    assert NOTE in answer and "does not state this year" not in answer
    assert "We could not confirm an explanation for the difference." in answer


@pytest.mark.parametrize("provider", ["groq", "gemini"])
def test_two_descriptions_of_a_method_are_not_a_stated_cause(provider):
    """In the saved control runs the models quoted what each side counts, but no sentence with a cause."""
    state = _replay("control", provider)
    _, answer = _answer(state)
    assert any("no quoted sentence states a cause" in w for w in state["verification_report"].warnings)
    assert "We could not confirm an explanation for the difference." in answer
