"""Offline tests: the page of the organization a claim is about is cited and named first."""

import pytest

from research_agent.answer_template import template_draft
from research_agent.citation_validator import validate_draft
from research_agent.statement_policy import build_statement_plan
from research_agent.synthesis_prompt import SYNTHESIS_SYSTEM_PROMPT
from research_agent.tests.live_replay import PC, replay_run
from research_agent.tests.test_citation_validator import _draft, _errors, _plan
from research_agent.tests.test_statement_policy import _c
from research_agent.tests.test_stage7_signoff import _item

TEXT = "Omdia reported that 250 million PCs were shipped in 2024"
STORE = [
    _item(1, "a.com", "Omdia reported that 250 million PCs were shipped in 2024."),
    _item(2, "b.com", "Omdia: 250 million PCs were shipped in 2024."),
    _item(3, "omdia.com", "250 million PCs were shipped in 2024."),
]


def _omdia(**extra):
    return _c(TEXT, ids=("E1", "E2", "E3"), organization_support={"Omdia": "primary"}, **extra)


def test_the_live_gartner_claim_names_gartner_first():
    statement = next(s for s in build_statement_plan(replay_run(PC)).statements if "1.3" in s.text)
    assert statement.sources == ["Gartner", "cxovoice.com", "businessworld.in"]
    assert statement.evidence_ids == ["E16", "E3", "E10"]


def test_it_also_works_for_an_organization_that_is_not_configured():
    plan = _plan(_omdia(), store=STORE)
    assert plan.statements[0].sources == ["omdia.com", "a.com", "b.com"]
    assert template_draft(plan, "en").sentences[0].text.startswith("According to omdia.com and a.com")


@pytest.mark.parametrize(("source", "valid"), [("omdia.com", True), ("omdia.com and a.com", True), ("a.com", False)])
def test_the_writer_may_not_name_only_another_site(source, valid):
    plan = _plan(_omdia(), store=STORE)
    errors = validate_draft(_draft(f"According to {source}, {TEXT}."), plan)
    assert (errors == []) is valid
    if not valid:
        assert errors == ["S1: name the source, exactly as written: omdia.com"]


def test_without_an_own_page_the_order_stays_and_any_source_may_be_named():
    claim = _c(TEXT, ids=("E2", "E1"), organization_support={"Omdia": "secondhand"})
    assert _plan(claim, store=STORE).statements[0].sources == ["b.com", "a.com"]
    assert _errors(claim, f"According to a.com, {TEXT}.", store=STORE) == []


def test_the_prompt_asks_for_the_first_source():
    assert "name the first entry of `sources`" in SYNTHESIS_SYSTEM_PROMPT
