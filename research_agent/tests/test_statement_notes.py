"""Offline tests for two notes: sources that measure different things, and one publisher's differing forecasts."""

import pytest

from research_agent.answer_template import render_answer, template_draft
from research_agent.citation_validator import validate_answer_text, validate_draft
from research_agent.statement_policy import build_statement_plan
from research_agent.tests.test_citation_validator import FIXTURES
from research_agent.tests.test_stage7_signoff import _item
from research_agent.tests.test_statement_policy import _c, _state

METRIC_NOTE = "the sources may measure different things"
FORECAST_NOTE = "the same publisher also gives a different forecast"


def _answer(plan):
    draft = template_draft(plan, "en")
    text = render_answer(plan, draft, "en")
    ids = {eid for s in plan.statements for eid in [*s.evidence_ids, *s.contradicting_ids]}
    assert validate_draft(draft, plan) == [] and validate_answer_text(text, plan, ids, "en") == []
    return text


# --- Different metrics in a conflict ---

def _conflict_plan(mine, other, claim="Electric car sales were 17 million in 2024"):
    store = [_item(1, "a.com", mine), _item(2, "b.com", other)]
    return build_statement_plan(_state([_c(claim, status="contradicted", against=("E2",))], store=store))


def test_frozen_contradiction_says_that_the_metrics_may_differ():
    plan = build_statement_plan(FIXTURES["contradiction"]())
    conflict = plan.statements[0]
    assert conflict.label == "conflict" and "different_metrics" in conflict.reasons
    line = _answer(plan).splitlines()[0]
    assert line.startswith("Sources disagree.") and METRIC_NOTE in line


@pytest.mark.parametrize(
    ("mine", "other", "noted"),
    [
        ("Sales reached 17 million in 2024.", "Registrations reached 14 million in 2024.", True),
        ("17 million cars were sold in 2024.", "14 million cars were delivered in 2024.", True),
        ("Shipments were 17 million in 2024.", "Production was 14 million in 2024.", True),
        ("Sales reached 17 million in 2024.", "Sales reached 14 million in 2024.", False),
        ("Sales reached 17 million in 2024.", "Only 14 million cars were sold in 2024.", False),
        ("Sales reached 17 million in 2024.", "Sales and registrations reached 14 million in 2024.", False),
        ("Sales reached 17 million in 2024.", "The total was 14 million in 2024.", False),
        # The claim says "sales", but its own source counts what the other source counts.
        ("Registrations were 17 million in 2024.", "Registrations were 14 million in 2024.", False),
    ],
)
def test_metric_note_needs_different_wording_in_the_sources(mine, other, noted):
    statement = _conflict_plan(mine, other).statements[0]
    assert statement.label == "conflict" and ("different_metrics" in statement.reasons) is noted


def test_metric_note_is_only_for_conflicts():
    store = [_item(1, "a.com", "Sales reached 17 million in 2024."), _item(2, "b.com", "Registrations reached 17 million in 2024.")]
    plan = build_statement_plan(_state([_c("Sales reached 17 million in 2024", ids=("E1", "E2"), status="consistent")], store=store))
    assert "different_metrics" not in plan.statements[0].reasons


# --- One publisher, different forecasts ---

LOW = "EV-Volumes forecasts that EVs will be 20.4% of European car sales in 2024"
HIGH = "EV-Volumes forecasts that EVs will be 25% of European car sales in 2024"


def _forecasts(first=LOW, second=HIGH, dates=("", ""), domains=("ev-volumes.com",) * 2, basis=("forecast",) * 2):
    store = [_item(n, domains[n - 1], text, published_date=dates[n - 1]) for n, text in enumerate((first, second), 1)]
    claims = [_c(text, ids=(f"E{n}",), data_basis=basis[n - 1]) for n, text in enumerate((first, second), 1)]
    return build_statement_plan(_state(claims, store=store))


def _reasons(plan):
    return [[r for r in s.reasons if r.startswith("publisher")] for s in plan.statements if s.label != "not_found"]


def test_frozen_ev_run_notes_both_ev_volumes_shares_only():
    plan = build_statement_plan(FIXTURES["ev"]())
    noted = [s.text for s in plan.statements if "publisher_differs" in s.reasons]
    assert len(noted) == 2 and "20.4%" in noted[0] and "25%" in noted[1]
    text = _answer(plan)
    assert text.count(FORECAST_NOTE) == 2 and "newer" not in text and "older" not in text


@pytest.mark.parametrize("dates", [("", ""), ("2024-09-01", ""), ("2024-09-01", "2024-09-01"), ("2024-09-01", "soon")])
def test_newer_is_never_claimed_without_two_different_dates(dates):
    plan = _forecasts(dates=dates)
    assert _reasons(plan) == [["publisher_differs"]] * 2
    assert "newer" not in _answer(plan) and "older" not in _answer(plan)


def test_with_both_dates_known_it_says_which_is_newer():
    plan = _forecasts(dates=("2024-09-01", "2024-02-01"))
    assert _reasons(plan) == [["publisher_older_differs"], ["publisher_newer_differs"]]
    newer, older = _answer(plan).splitlines()
    assert "an older forecast by the same publisher differs" in newer
    assert "a newer forecast by the same publisher differs" in older


@pytest.mark.parametrize(
    "changes",
    [
        {"second": LOW.replace("20.4%", "20.4 percent")},  # the same figure
        {"second": HIGH.replace("2024", "2025")},
        {"second": HIGH.replace("European", "Chinese")},
        {"second": HIGH.replace("car sales", "car production")},
        {"second": "EV-Volumes forecasts that European EV sales will grow by 25% in 2024"},  # growth, not a share
        {"second": "EV-Volumes forecasts European EV sales of 3 million in 2024"},  # another kind of figure
        {"second": HIGH.replace("in 2024", "in the first half of 2024")},
        {"domains": ("ev-volumes.com", "rhomotion.com")},
        {"basis": ("forecast", "actual")},
    ],
)
def test_forecasts_that_are_not_comparable_get_no_note(changes):
    assert _reasons(_forecasts(**changes)) == [[], []]


def test_withheld_forecast_is_not_mentioned():
    store = [_item(1, "ev-volumes.com", LOW), _item(2, "ev-volumes.com", "No figure here in 2024.")]
    plan = build_statement_plan(_state(
        [_c(LOW, data_basis="forecast"), _c(HIGH, ids=("E2",), data_basis="forecast")], store=store
    ))
    assert [s.label for s in plan.statements][:2] == ["attributed", "withheld"] and _reasons(plan) == [[], []]
