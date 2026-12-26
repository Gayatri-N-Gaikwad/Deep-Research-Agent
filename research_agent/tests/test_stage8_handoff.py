"""Offline tests for what Stage 7 hands to Stage 8, and how warnings relate to claims."""

import pytest

from research_agent.data_basis import data_years
from research_agent.evidence_models import VerificationReport
from research_agent.indic_text import fold
from research_agent.nodes.cross_verification import _check_explanation_periods, _claim_warnings
from research_agent.nodes.refinement_planner import refinement_planner
from research_agent.nodes.refinement_search import refinement_search
from research_agent.nodes.refinement_verification import refinement_verification
from research_agent.nodes.sufficiency_check import sufficiency_check
from research_agent.organization_config import organizations_named_in
from research_agent.refinement_models import RefinementPlan, RefinementQuery
from research_agent.tests.test_stage7_signoff import (
    BNEF_CLAIM, FIGURES, IEA_ACTUAL, REASON, REASONS, STORE,
    _LLM, _claim, _gate, _item, _replay, _report, _second_round, _verify, with_real_quotes,
)

PLAIN_QUERY = "Europe EV market"  # names no organization and asks for no reason
UNSET = "not set by Stage 7"
HANDOFF = ("unresolved_issues", "carried_conflicts", "verification_warnings", "verification_report_caveat")
SEARCH = RefinementQuery(
    query="methods", trigger="uncovered", target=REASONS, target_sub_query=REASONS,
    strategy="reformulate", rationale="gap",
)


AGREED_REASON = REASON.model_copy(update={"supporting_ids": ["E3", "E4"], "status": "consistent"})


class _Failing:
    """Stand-in for an LLM or a search client whose every call fails."""

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        raise RuntimeError("provider down")

    def search(self, **_kwargs):
        raise RuntimeError("search down")


class _NoResults:
    def search(self, **_kwargs):
        return {"results": []}


def _open_gate(**extra):
    """A real first gate that continues, because REASONS has no claim."""
    state = _gate([IEA_ACTUAL], STORE, raw_query=PLAIN_QUERY)
    assert state["stop_reason"] is None
    return {**state, **dict.fromkeys(HANDOFF, UNSET), **extra}


def _reverified(first_claims, second_claims):
    """Gate, real re-verification round (which writes the round record), then gate again."""
    first = _gate(first_claims, STORE, raw_query=PLAIN_QUERY)
    second = refinement_verification(
        {**first, "refinement_plan": [SEARCH], "last_changed_count": 1}, llm=_LLM(_report(*second_claims))
    )
    return sufficiency_check(second, clock=lambda: 0.0)


def _warnings(claims, store, **state):
    return _verify(claims, store, **state)["verification_report"].warnings


def _regate(now=0.0, **extra):
    return sufficiency_check(_open_gate(**extra), clock=lambda: now)


STOPS = {
    "sufficient": lambda: _regate(verification_report=_report(IEA_ACTUAL, AGREED_REASON)),
    "empty_plan": lambda: _regate(sub_queries=[]),
    "unverified_after_retry": lambda: _regate(iteration_count=1, verification_report=_report(rating="unverified")),
    "no_new_evidence": lambda: refinement_search(_open_gate(refinement_plan=[SEARCH]), client=_NoResults()),
    "no_progress": lambda: _regate(iteration_count=1),
    "budget_exhausted": lambda: _regate(iteration_count=1, reports_by_round={}),
    "time_budget_exhausted": lambda: _regate(now=10_000.0),
    "no_new_queries": lambda: refinement_planner(_open_gate(), llm=_LLM(RefinementPlan(queries=[]))),
    "planner_failed": lambda: refinement_planner(_open_gate(), llm=_Failing()),
    "search_failed": lambda: refinement_search(_open_gate(refinement_plan=[SEARCH]), client=_Failing()),
    "reverification_failed": lambda: refinement_verification(
        _open_gate(refinement_plan=[SEARCH], last_new_evidence_ids={"methods": ["E4"]}), llm=_Failing()
    ),
}


@pytest.mark.parametrize("stop_reason", STOPS)
def test_every_stop_fills_the_handoff(stop_reason):
    out = STOPS[stop_reason]()
    assert out["stop_reason"] == stop_reason
    assert UNSET not in [out[field] for field in HANDOFF]
    report = out["verification_report"]
    assert isinstance(report, VerificationReport)
    if stop_reason not in ("sufficient", "empty_plan"):
        assert ("uncovered", REASONS) in {(i.type, i.sub_query) for i in out["unresolved_issues"]}
    store_ids = {item.id for item in out["evidence_store"]}
    assert all({*c.supporting_ids, *c.contradicting_ids} <= store_ids for c in report.claims)


def test_both_sides_of_a_carried_conflict_can_be_recovered():
    disputed = _claim("Europe's EV share was 20% in 2024", ids=("E1",), status="contradicted", against=("E3",))
    out = _reverified([IEA_ACTUAL], [disputed])
    [issue] = out["carried_conflicts"]
    assert issue.evidence_ids == ["E1", "E3"]  # one list: the sides are lost here
    [original] = [
        claim for report in out["reports_by_round"].values() for claim in report.claims
        if (claim.sub_query, claim.claim, claim.status) == (issue.sub_query, issue.target, "contradicted")
    ]
    assert (original.supporting_ids, original.contradicting_ids) == (["E1"], ["E3"])


# --- Special hyphens and spaces, which Groq writes in names and figures ---

@pytest.mark.parametrize("name", ["EV\u2011Volumes", "EV\u2010Volumes", "Rho\u00a0Motion", "Rho\u202fMotion"])
def test_special_hyphens_and_spaces_do_not_hide_an_organization(name):
    assert organizations_named_in(f"{name} forecast 3 million sales") == [
        "EV-Volumes" if name.startswith("EV") else "Rho Motion"
    ]


def test_fold_keeps_the_en_dash_that_marks_year_ranges():
    assert fold("2020\u20132022") == "2020\u20132022"
    assert data_years("sales in 2020\u20132022") == {2020, 2021, 2022}


@pytest.mark.parametrize("name", ["ev_2024.json", "smartphones_2024.json"])
def test_frozen_runs_keep_their_stop_reasons(name):
    assert _replay(name)["stop_reason"] is None
    assert _replay(name, iteration_count=1)["stop_reason"] == "budget_exhausted"


def test_ev_volumes_claims_of_the_live_run_are_primary():
    claims = _replay("ev_2024.json")["verification_report"].claims
    assert [c.source_kind for c in claims if c.claim.startswith("EV\u2011Volumes")] == ["primary", "primary"]


# --- Which warnings can be traced to a claim ---

REDDIT = _item(5, "reddit.com", "Europe's EV share was 20% in 2024.")
OLD_METHODS = _item(6, "b.com", "In 2026 trackers differ from the IEA because some count hybrids.")
WARNING_STORE = [*STORE, REDDIT, OLD_METHODS]


@pytest.mark.parametrize(
    ("claim", "warning"),
    [
        (_claim("Europe's EV share was 20% in 2024", ids=("E5",)),
         "claim is supported only by low-authority domains (reddit.com): "),
        (_claim("Trackers differed in 2024", REASONS, ("E4",)),
         "claim states 2024 but no supporting source's content mentions it: "),
        (_claim("Trackers differ on hybrids", REASONS, ("E6",), answer_type="explanation",
                quotes=[{"evidence_id": "E6", "text": "In 2026 trackers differ from the IEA"}]),
         "reason dropped, E6 is about 2026, not 2024: "),
    ],
)
def test_warnings_that_end_with_the_claim_text(claim, warning):
    assert warning + claim.claim in _warnings([claim], WARNING_STORE)


def test_named_organization_warning_does_not_say_which_claim_it_means():
    first = _claim("The IEA counts hybrids", REASONS, ("E4",))
    second = _claim("The IEA tracks Europe", REASONS, ("E4",))
    about_iea = [w for w in _warnings([first, second], WARNING_STORE) if w.startswith("claim names IEA")]
    assert about_iea == ["claim names IEA but is supported only by a.com"]  # one warning, two claims


def test_merged_report_keeps_a_warning_about_another_rounds_version_of_a_claim():
    """So matching by claim text can blame a well-supported claim; recomputing cannot."""
    text = "Europe's EV share was 20% in 2024"
    strong = _claim(text, ids=("E1", "E3"), status="consistent", data_basis="actual")
    weak = _claim(text, ids=("E5",), data_basis="actual")
    out = _second_round([strong], [weak, REASON], WARNING_STORE, raw_query=PLAIN_QUERY)
    report = out["verification_report"]
    [final] = [claim for claim in report.claims if claim.claim == text]
    assert final.supporting_ids == ["E1", "E3"]
    assert f"claim is supported only by low-authority domains (reddit.com): {text}" in report.warnings
    assert _claim_warnings(final, {item.id: item for item in out["evidence_store"]}) == []


def test_dispute_warnings_match_carried_conflicts_by_sub_query():
    disputed = _claim("Europe's EV share was 20% in 2024", ids=("E1",), status="contradicted", against=("E3",))
    out = _reverified([IEA_ACTUAL, REASON], [disputed, REASON])
    warned = {
        claim.claim for claim in out["verification_report"].claims
        if f"contradicted by round 1 evidence: {claim.claim}" in out["verification_warnings"]
    }
    carried = {issue.sub_query for issue in out["carried_conflicts"]}
    assert warned == {c.claim for c in out["verification_report"].claims if c.sub_query in carried}
    assert warned == {IEA_ACTUAL.claim}


@pytest.mark.parametrize("name", ["ev_2024.json", "smartphones_2024.json"])
def test_claim_warnings_of_the_live_runs_can_be_recomputed_from_the_final_state(name):
    """Recomputing gives exactly the warnings about kept claims; a reason about another year is gone."""
    out = _replay(name, with_real_quotes, iteration_count=1)
    items = {item.id: item for item in out["evidence_store"]}
    recomputed = set()
    for claim in out["verification_report"].claims:
        recomputed.update(_claim_warnings(claim, items))
        if claim.answer_type == "unknown":  # Stage 7 resets an explanation of the wrong period to this
            again = claim.model_copy(update={"answer_type": "explanation"})
            recomputed.update(_check_explanation_periods([again], items, {}, {2024})[1])
    reported = {
        w for w in out["verification_warnings"]
        if not w.startswith(("named organization not represented", "publication date unknown", "reason dropped"))
    }
    assert recomputed == reported
    assert any(w.startswith("reason dropped") and "not 2024: " in w for w in out["verification_warnings"])


def test_publication_date_warning_is_general_and_recognizable():
    [warning] = [w for w in _warnings([IEA_ACTUAL, BNEF_CLAIM], STORE, raw_query=PLAIN_QUERY) if "publication date" in w]
    assert warning.startswith("publication date unknown for E1, E3;")
    assert IEA_ACTUAL.claim not in warning


def test_contradiction_without_a_cited_source_stays_marked_on_the_claim():
    claim = _claim("Europe's EV share was 20% in 2024", ids=("E1",), status="contradicted")
    [checked] = _verify([claim], STORE)["verification_report"].claims
    assert checked.status == "single_source"
    assert "no contradicting source cited" in checked.note
    assert checked.sub_query == FIGURES
