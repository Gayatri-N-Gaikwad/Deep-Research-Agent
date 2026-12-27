"""Offline tests: a later round that repeats a claim with fewer figures does not lose the others."""

import json
from pathlib import Path

import pytest

from research_agent.evidence_models import EvidenceItem, VerificationReport
from research_agent.nodes.sufficiency_check import merge_reports, sufficiency_check
from research_agent.state import create_initial_state
from research_agent.tests.test_stage7_signoff import _claim, _item

RUN = json.loads(
    (Path(__file__).parent / "fixtures" / "live_runs" / "iea_rho_motion_2024.json").read_text(encoding="utf-8")
)
SQ = RUN["sub_queries"][1]
STORE = [EvidenceItem(**item, normalized_url=item["url"], retrieved_at="now") for item in RUN["evidence"]]
FULL = "Rho Motion reported 17.1 million EVs sold globally in 2024, up 25% from 2023"
SHORT = "Rho Motion reported 17.1 million EVs sold globally in 2024"
NAMED = {"Rho Motion": "primary"}


def _c(text, ids=("E3",), status="single_source", **fields):
    fields = {"data_basis": "actual", "answer_type": "figure", "organization_support": NAMED, **fields}
    against = fields.pop("contradicting_ids", [])
    return _claim(text, SQ, ids, status, **fields).model_copy(update={"contradicting_ids": against})


def _report(*claims):
    return VerificationReport(claims=list(claims), overall_reliability="medium", summary="s")


def _merged(earlier, *later, store=STORE):
    reports = {0: _report(earlier), 1: _report(*later)}
    report, _ = merge_reports(reports, [SQ], raw_query=RUN["raw_query"], evidence_store=store)
    return [claim.claim for claim in report.claims], report.warnings


def test_live_run_keeps_the_growth_figure_that_the_second_round_left_out():
    claims, warnings = _merged(_c(FULL), _c(SHORT))
    assert claims == [FULL]
    assert warnings == [f"fuller claim kept from round 0: {FULL}"]


def test_the_gate_applies_it_to_the_final_report():
    state = {
        **create_initial_state(RUN["raw_query"]), "difficulty": "deep", "sub_queries": [SQ],
        "evidence_store": STORE, "iteration_count": 1, "reports_by_round": {0: _report(_c(FULL))},
        "verification_report": _report(_c(SHORT)),
    }
    out = sufficiency_check(state, clock=lambda: 0.0)
    assert [claim.claim for claim in out["verification_report"].claims] == [FULL]


@pytest.mark.parametrize(("why", "earlier", "later"), [
    ("another source", _c(FULL), _c(SHORT, ids=("E11",))),
    ("one more source", _c(FULL), _c(SHORT, ids=("E3", "E11"), status="consistent")),
    ("another metric", _c(FULL.replace("sold", "produced")), _c(SHORT)),
    ("no metric", _c("Rho Motion: 17.1 million EVs in 2024, up 25%"), _c("Rho Motion: 17.1 million EVs in 2024")),
    ("another year", _c(FULL.replace("in 2024, up 25% from 2023", "in 2023, up 25%")), _c(SHORT)),
    ("another main figure", _c("Rho Motion reported 11 million EVs sold in 2024, 17.1 million globally"), _c(SHORT)),
    ("a figure of the later claim is missing", _c(FULL), _c(SHORT + ", up 27%")),
    ("no extra figure", _c(SHORT + " worldwide"), _c(SHORT)),
    ("figure not in the source", _c(FULL.replace("25%", "35%")), _c(SHORT)),
    ("misattributed", _c(FULL, organization_support={"Rho Motion": "misattributed"}), _c(SHORT)),
    ("contradicted earlier", _c(FULL, status="contradicted", contradicting_ids=["E11"]), _c(SHORT)),
])
def test_the_later_claim_stays_unless_every_condition_holds(why, earlier, later):
    claims, warnings = _merged(earlier, later)
    assert claims == [later.claim], why
    assert not any("fuller claim" in warning for warning in warnings)


def test_a_forecast_does_not_replace_an_actual_figure():
    """An earlier forecast may be shown beside the actual figure, as before, but never instead of it."""
    claims, warnings = _merged(_c(FULL, data_basis="forecast"), _c(SHORT))
    assert claims[0] == SHORT
    assert not any("fuller claim" in warning for warning in warnings)


def test_a_dispute_in_the_later_round_keeps_the_later_claims():
    dispute = _c("Rho Motion reported growth of 25% in 2024", status="contradicted", contradicting_ids=["E11"])
    assert _merged(_c(FULL), _c(SHORT), dispute)[0] == [SHORT, dispute.claim]


def test_a_figure_that_the_later_round_gives_in_its_own_claim_is_not_repeated():
    growth = _c("Rho Motion reported global EV sales grew 25% in 2024")
    assert _merged(_c(FULL), _c(SHORT), growth)[0] == [SHORT, growth.claim]


def test_a_claim_with_a_new_support_warning_is_not_kept():
    """The earlier claim must be no weaker under the checks made now."""
    store = [_item(3, "rhomotion.com", "Rho Motion: 17.1 million sold in 2024, up 25%.")]
    full, short = "BNEF and Rho Motion counted 17.1 million EVs sold in 2024, up 25%", SHORT
    assert _merged(_c(full), _c(short), store=store)[0] == [short]


def test_an_unchanged_later_report_is_returned_as_it_is():
    reports = {0: _report(_c(SHORT)), 1: _report(_c(SHORT))}
    assert merge_reports(reports, [SQ], raw_query=RUN["raw_query"], evidence_store=STORE)[0] is reports[1]
