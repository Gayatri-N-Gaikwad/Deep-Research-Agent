"""Offline tests: pages that repeat an organization's own figure are one origin with it."""

import pytest

from research_agent.answer_template import render_answer, template_draft
from research_agent.citation_validator import validate_draft
from research_agent.statement_policy import build_statement_plan, decide_confidence
from research_agent.tests.live_replay import EV_SECOND, PC, replay_run
from research_agent.tests.test_citation_validator import _draft, _plan
from research_agent.tests.test_stage7_signoff import _item
from research_agent.tests.test_statement_policy import _c

RHO = "Rho Motion reported that 17.1 million electric vehicles were sold in 2024"
PLAIN = "17.1 million electric vehicles were sold in 2024"
OWN = _item(1, "rhomotion.com", "17.1 million electric vehicles were sold in 2024.")


def _statement(text, *others):
    """Label a consistent claim whose other pages are cited before Rho Motion's own."""
    store = [OWN, *(_item(n, domain, content, title) for n, (domain, content, title) in enumerate(others, start=2))]
    support = {"Rho Motion": "primary"} if "Rho" in text else {}
    claim = _c(text, ids=[f"E{n}" for n in range(len(store), 0, -1)], status="consistent", organization_support=support)
    return _plan(claim, store=store).statements[0]


@pytest.mark.parametrize("text", [RHO, PLAIN])
@pytest.mark.parametrize(("content", "title"), [
    ("Sales reached 17.1 million in 2024, according to Rho Motion.", "EV news"),
    ("In 2024, 17.1 million electric vehicles were sold.", "Record EV sales: Rho Motion"),
])
def test_pages_that_repeat_the_figure_do_not_make_a_fact(text, content, title):
    statement = _statement(text, ("a.com", content, title), ("b.com", content, title))
    assert (statement.label, statement.reasons) == ("attributed", ["same_origin"])
    assert statement.sources[0] == "Rho Motion" and statement.evidence_ids[0] == "E1"


@pytest.mark.parametrize("text", [RHO, PLAIN])
@pytest.mark.parametrize(("domain", "content"), [
    ("ev-volumes.com", "17.1 million electric vehicles were sold in 2024."),
    ("a.com", "By our own count, 17.1 million electric vehicles were sold in 2024."),
    ("a.com", "17.1 million electric vehicles were sold in 2024, according to EV-Volumes."),
])
def test_independent_data_for_the_same_figure_counts_separately(text, domain, content):
    assert _statement(text, (domain, content, "EV sales")).label == "fact"


@pytest.mark.parametrize("content", [
    "17.1 million electric vehicles were sold in 2024.",  # no source given
    "17.1 million electric vehicles were sold in 2024, according to Jane Smith.",  # nobody we know
    "Unlike BNEF, others say 17.1 million electric vehicles were sold in 2024.",  # only mentioned
    "\u201cOur data show 17.1 million electric vehicles were sold in 2024,\u201d an analyst said.",  # whose data?
])
def test_a_page_whose_independence_is_unknown_is_not_a_second_origin(content):
    statement = _statement(PLAIN, ("a.com", content, "EV sales"))
    assert (statement.label, statement.reasons) == ("attributed", ["independence_unknown"])


def test_an_own_data_page_that_also_credits_the_organization_is_not_independent():
    text = "By our count, 17.1 million electric vehicles were sold in 2024. This uses figures published by Rho Motion."
    assert _statement(PLAIN, ("a.com", text, "EV sales")).label == "attributed"


def test_an_unnamed_claim_is_attributed_to_the_organization_and_not_to_the_other_site():
    page = ("a.com", "Sales reached 17.1 million in 2024, according to Rho Motion.", "EV news")
    store = [OWN, _item(2, *page)]
    plan = _plan(_c(PLAIN, ids=("E2", "E1"), status="consistent"), store=store)
    assert template_draft(plan, "en").sentences[0].text.startswith("According to Rho Motion and a.com")
    assert validate_draft(_draft(f"According to Rho Motion, {PLAIN}."), plan) == []
    assert validate_draft(_draft(f"According to a.com, {PLAIN}."), plan) == ["S1: name the source, exactly as written: Rho Motion"]


@pytest.mark.parametrize(("run", "figure"), [(EV_SECOND, "17.1"), (PC, "1.3")])
def test_the_two_live_facts_become_attributed(run, figure):
    plan = build_statement_plan(replay_run(run))
    statement = next(s for s in plan.statements if figure in s.text and s.label != "withheld")
    assert (statement.label, statement.reasons) == ("attributed", ["same_origin"])
    assert "these sites repeat one original report" in render_answer(plan, template_draft(plan, "en"), "en")
    assert decide_confidence(plan, "high") == "medium"
