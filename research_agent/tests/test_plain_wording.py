"""Offline tests: gaps and caveats are plain sentences, without sub-queries or internal codes."""

from pathlib import Path
import re

import pytest

from research_agent.answer_models import Caveat, Statement, StatementPlan
from research_agent.answer_template import WORDING, caveat_texts, gap_lines, render_answer, template_draft
from research_agent.statement_policy import build_statement_plan
from research_agent.tests.test_citation_validator import FIXTURES
from research_agent.tests.test_stage7_signoff import _replay
from research_agent.tests.test_statement_policy import _c, _state

LIVE = "Compare global EV sales in 2024 as reported by the IEA and Rho Motion, and explain any difference."
SQ = "Rho Motion global electric vehicle sales report 2024 data and methodology"
STOP_REASONS = set(re.findall(r"^- `(\w+)`:", (Path(__file__).parents[2] / "README.md").read_text(encoding="utf-8").split(
    "## Stage 7 stop reasons")[1].split("\n## ")[0], re.MULTILINE)) - {"sufficient"}


def _gap(reason, text, sub_query=SQ, question=LIVE):
    statement = Statement(id="S1", label="not_found", text=text, sub_query=sub_query, reasons=[reason])
    line, = gap_lines(StatementPlan(statements=[statement], questions=[question, sub_query]), "en")
    return line


@pytest.mark.parametrize(("reason", "text", "expected"), [
    ("missing_figure", "IEA", "We could not confirm the IEA's actual full-year figure for 2024."),
    ("missing_figure", "Rho Motion", "We could not confirm Rho Motion's actual full-year figure for 2024."),
    ("missing_figure", "automotive trackers", "We could not confirm automotive trackers' actual full-year figure for 2024."),
    ("missing_organization", "IEA", "We could not confirm anything from the IEA."),
    ("forecast_only", "2024", "We could not confirm an actual figure for 2024."),
    ("unanswered_part", LIVE, "We could not confirm an explanation for the difference."),
    ("uncovered", SQ, "We could not answer the part about Rho Motion."),
    ("all_withheld", SQ, "We could not confirm an answer to the part about Rho Motion."),
    ("nothing_researched", LIVE, "We could not complete any research for this question."),
])
def test_gap_wording(reason, text, expected):
    assert _gap(reason, text) == expected


def test_only_names_from_the_users_question_are_used():
    """The planner's own hints, such as BNEF here, mean nothing to the user."""
    hinted = "BNEF European EV sales 2024"
    assert _gap("uncovered", hinted, hinted) == "We could not answer one part of the question."
    both = "Comparison of IEA and Rho Motion figures"
    assert _gap("uncovered", both, both) == "We could not answer the part about the IEA and Rho Motion."


def test_a_question_about_reasons_other_than_a_difference():
    question = "Why did EV sales fall in Germany in 2024?"
    assert _gap("unanswered_part", question, question=question) == "We could not confirm an explanation of the reasons."


def test_equal_gap_lines_are_shown_once():
    gaps = [Statement(id=f"S{n}", label="not_found", text=q, sub_query=q, reasons=["uncovered"]) for n, q in enumerate("ab")]
    assert gap_lines(StatementPlan(statements=gaps, questions=["q"]), "en") == ["We could not answer one part of the question."]


def _withheld(support, *claims, question=LIVE):
    claims = [_c(text, organization_support=support, sub_query=SQ) for text in claims]
    plan = build_statement_plan(_state(claims, raw_query=question, sub_queries=(SQ,)))
    return [text for text in caveat_texts(plan, "en") if "left out" in text]


def test_withheld_claims_name_only_the_organization_that_is_not_credited():
    assert _withheld({"IEA": "misattributed"}, "The IEA counted 17 million sales in 2024") == [
        "We left out a claim about the IEA because we could not confirm that it comes from the IEA."
    ]
    assert _withheld({"IEA": "primary", "Gartner": "misattributed"}, "The IEA and Gartner counted 17 million in 2024") == [
        "We left out a claim because we could not confirm that it comes from the organization it names."
    ]


def test_every_withheld_claim_is_counted():
    assert _withheld({}, "Sales reached 99 million in 2024") == [
        "We left out a claim because we could not confirm its figure in the cited source."
    ]
    assert _withheld({}, "Sales reached 99 million in 2024", "Sales reached 98 million in 2024") == [
        "We left out 2 claims because we could not confirm their figures in the cited sources."
    ]


def test_every_stop_reason_has_a_plain_sentence():
    assert len(STOP_REASONS) == 10
    for language in WORDING:
        assert set(WORDING[language]["stopped"]) == STOP_REASONS
    for reason in STOP_REASONS:
        text, = caveat_texts(StatementPlan(statements=[], caveats=[Caveat(code="stopped_early", detail=reason)]), "en")
        assert reason not in text and "_" not in text
    assert WORDING["en"]["stopped"]["budget_exhausted"] == "Some points are still open because we reached the search limit."


def test_undated_sources():
    def text(*ids):
        return caveat_texts(StatementPlan(statements=[], caveats=[Caveat(code="publication_date_unknown", evidence_ids=ids)]), "en")

    assert text("E1", "E3") == ["We could not tell when these sources were published: E1, E3."]
    assert text("E1") == ["We could not tell when this source was published: E1."]


@pytest.mark.parametrize("state", [
    lambda: _replay("ev_2024.json", iteration_count=1), lambda: _replay("smartphones_2024.json", iteration_count=1),
    *FIXTURES.values(),
])
def test_frozen_answers_show_no_sub_query_or_code(state):
    state = state()
    plan = build_statement_plan(state)
    written = "\n".join([*gap_lines(plan, "en"), *caveat_texts(plan, "en")])
    assert not any(sub_query in written for sub_query in state["sub_queries"])
    assert "_" not in written
    assert render_answer(plan, template_draft(plan, "en"), "en").count("Not found") == 0
