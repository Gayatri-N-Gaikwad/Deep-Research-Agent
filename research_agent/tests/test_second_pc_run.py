"""Offline tests for the live PC run of 2026-12-26 22:33: one line per gap, and what it must not claim."""

import pytest

from research_agent.answer_models import Statement, StatementPlan
from research_agent.answer_template import caveat_texts, gap_lines, render_answer, template_draft
from research_agent.citation_validator import validate_answer_text
from research_agent.figures import figures_in, same_figure
from research_agent.nodes.sufficiency_check import sufficiency_check
from research_agent.statement_policy import build_statement_plan, decide_confidence
from research_agent.tests.live_replay import PC_SECOND, load_run, replay_run, verify_round

QUESTION = "Compare global PC shipments in 2024 as reported by IDC and Gartner, and explain any difference."
METHOD = "methodology differences between IDC and Gartner personal computer shipment tracking"
EXPLANATION_GAP = "We could not find a checked explanation for the difference."
PART_GAP = "We could not answer the part about IDC and Gartner."


def _answer(state):
    plan = build_statement_plan(state)
    text = render_answer(plan, template_draft(plan, "en"), "en")
    assert validate_answer_text(text, plan, {item.id for item in state["evidence_store"]}, "en") == []
    return plan, text


def test_the_live_run_names_only_the_missing_explanation():
    plan, text = _answer(replay_run(PC_SECOND))
    assert "262.7 million" in text and "245.3 million" in text
    assert text.splitlines()[-1] == EXPLANATION_GAP and "We could not answer" not in text
    # The gap itself stays in the plan, so it still counts against the confidence.
    assert ["uncovered"] in [s.reasons for s in plan.statements] and decide_confidence(plan, "high") != "high"


def _figure(name, text="262.7 million PCs were shipped in 2024", **extra):
    return Statement(id="S1", label="hedged", text=f"{name} reported {text}", sub_query="s", sources=["a.com"], **extra)


def _gap(reason, sub_query=METHOD, text=METHOD):
    return Statement(id="S9", label="not_found", text=text, sub_query=sub_query, reasons=[reason])


UNEXPLAINED = _gap("unanswered_part", text=QUESTION)


@pytest.mark.parametrize("statements", [
    [_figure("IDC"), UNEXPLAINED],  # nothing from Gartner
    [_figure("IDC"), _figure("Gartner", "that shipments grew"), UNEXPLAINED],  # no figure from Gartner
    [_figure("IDC"), _figure("Gartner", is_forecast=True), UNEXPLAINED],  # only a forecast from Gartner
    [_figure("IDC"), _figure("Gartner")],  # no other line says that something is missing
])
def test_the_part_stays_listed_when_more_than_the_explanation_is_missing(statements):
    assert PART_GAP in gap_lines(StatementPlan(statements=[*statements, _gap("uncovered")], questions=[QUESTION]), "en")


def test_an_open_part_that_is_not_about_the_difference_stays_listed():
    other = "IDC and Gartner tablet shipments 2024"
    plan = StatementPlan(
        statements=[_figure("IDC"), _figure("Gartner"), _gap("uncovered", other, other), UNEXPLAINED], questions=[QUESTION]
    )
    assert gap_lines(plan, "en") == [PART_GAP, EXPLANATION_GAP]


def _states():
    """The whole run, and its second round alone, where nothing outweighs the wrong claim."""
    run = load_run(PC_SECOND)
    alone = verify_round({**run, "rounds": [{**run["rounds"][1]}]}, 0, items=None)[0]
    return [replay_run(PC_SECOND), sufficiency_check(alone, clock=lambda: 0.0)]


@pytest.mark.parametrize("which", [0, 1])
def test_a_vendors_figure_is_never_given_as_gartners_total(which):
    run = load_run(PC_SECOND)
    [case] = run["must_not_claim"]
    assert case["text"] == "Gartner reported 62.5 million PCs worldwide"
    assert any(case["figure"] in claim["claim"] for claim in run["rounds"][1]["response"]["claims"])  # the model said it
    state = _states()[which]
    plan, text = _answer(state)
    [wrong] = figures_in(case["figure"])
    said = figures_in("\n".join([text, *caveat_texts(plan, "en")]))
    assert not any(same_figure(figure, wrong) for figure in said)
