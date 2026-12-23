"""Mocked offline unit tests for Stage 7a models, config, and Sufficiency Gate."""

import ast
from pathlib import Path
import subprocess
import sys

import pytest

from research_agent import refinement_config
from research_agent.evidence_models import Claim, EvidenceItem, VerificationReport
from research_agent.nodes.sufficiency_check import (
    build_unresolved_issues,
    compute_trigger_fingerprint,
    count_open_issues_with_history,
    dropped_contradicted_claims,
    extract_triggers,
    finalize_refinement_stop,
    report_regression_components,
    score_report,
    sufficiency_check,
    verification_warnings_for,
)
from research_agent.refinement_config import (
    MAX_ITERATIONS,
    REFINEMENT_TIME_BUDGET_S,
    get_recursion_limit,
)
from research_agent.state import ResearchState, create_initial_state


def _make_claim(
    claim: str,
    sub_query: str,
    status: str = "consistent",
    supporting_ids: list[str] | None = None,
    contradicting_ids: list[str] | None = None,
    note: str = "",
) -> Claim:
    return Claim(
        claim=claim,
        sub_query=sub_query,
        supporting_ids=supporting_ids or ["E1", "E2"],
        contradicting_ids=contradicting_ids or ([] if status != "contradicted" else ["E3"]),
        status=status,  # type: ignore[arg-type]
        note=note,
    )


def _make_evidence_item(eid: str = "E1") -> EvidenceItem:
    return EvidenceItem(
        id=eid,
        url=f"https://example.com/{eid.lower()}",
        normalized_url=f"https://example.com/{eid.lower()}",
        domain="example.com",
        title="Title",
        content="Content",
        track_ids=[0],
        matched_sub_queries=["sq1"],
        batch_index=0,
        rank=1,
        retrieved_at="2026-01-01T00:00:00Z",
    )


def _state_with(
    report: VerificationReport | None,
    *,
    sub_queries: list[str] | None = None,
    iteration_count: int = 0,
    last_changed_count: int | None = None,
    trigger_fingerprints: list[str] | None = None,
    loop_started_at: float | None = None,
    evidence_store: list[EvidenceItem] | None = None,
) -> ResearchState:
    state = create_initial_state("Test deep query")
    state["difficulty"] = "deep"
    state["sub_queries"] = sub_queries if sub_queries is not None else ["sq1", "sq2"]
    state["verification_report"] = report
    state["iteration_count"] = iteration_count
    state["last_changed_count"] = last_changed_count
    state["trigger_fingerprints"] = trigger_fingerprints or []
    state["loop_started_at"] = loop_started_at
    state["evidence_store"] = evidence_store or []
    return state


def test_clean_report_stops_sufficient():
    """1. Clean report with consistent claims stops with 'sufficient'."""
    report = VerificationReport(
        claims=[
            _make_claim("Claim 1", "sq1", "consistent"),
            _make_claim("Claim 2", "sq2", "consistent"),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="All consistent.",
    )
    out = sufficiency_check(_state_with(report), clock=lambda: 100.0)
    assert out["stop_reason"] == "sufficient"
    assert out["unresolved_issues"] == []
    assert out["loop_started_at"] == 100.0


def test_clean_report_at_max_iterations_stops_sufficient_not_budget_exhausted():
    """2. Clean report with iteration_count == MAX_ITERATIONS stops as 'sufficient', not 'budget_exhausted'."""
    report = VerificationReport(
        claims=[
            _make_claim("Claim 1", "sq1", "consistent"),
            _make_claim("Claim 2", "sq2", "consistent"),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="Clean after refinement.",
    )
    out = sufficiency_check(
        _state_with(
            report,
            iteration_count=MAX_ITERATIONS,
            last_changed_count=2,
            trigger_fingerprints=["uncovered:sq2"],
            loop_started_at=10.0,
        ),
        clock=lambda: 20.0,
    )
    assert out["stop_reason"] == "sufficient"
    assert out["unresolved_issues"] == []


def test_contradicted_claim_with_budget_remaining_continues():
    """3. Contradicted claim with budget remaining continues (stop_reason is None)."""
    report = VerificationReport(
        claims=[
            _make_claim("Conflicting metric", "sq1", "contradicted", supporting_ids=["E1"], contradicting_ids=["E2"], note="E1 vs E2"),
            _make_claim("Consistent metric", "sq2", "consistent"),
        ],
        conflicts=["E1 vs E2"],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="Conflict found.",
    )
    out = sufficiency_check(_state_with(report, iteration_count=0), clock=lambda: 50.0)
    assert out["stop_reason"] is None
    assert out["unresolved_issues"] == []
    assert len(out["trigger_fingerprints"]) == 1


def test_triggers_at_max_iterations_stops_budget_exhausted():
    """4. Triggers present at iteration_count == MAX_ITERATIONS with no earlier match -> budget_exhausted."""
    report = VerificationReport(
        claims=[
            _make_claim("Conflict on sq2", "sq2", "contradicted", supporting_ids=["E1"], contradicting_ids=["E2"], note="Conflict"),
        ],
        conflicts=["Conflict"],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="Still conflicted.",
    )
    out = sufficiency_check(
        _state_with(
            report,
            iteration_count=MAX_ITERATIONS,
            last_changed_count=1,
            trigger_fingerprints=["uncovered:sq1"],  # differs from current fp so no_progress doesn't fire
            loop_started_at=10.0,
        ),
        clock=lambda: 20.0,
    )
    assert out["stop_reason"] == "budget_exhausted"
    assert len(out["unresolved_issues"]) == 1
    assert out["unresolved_issues"][0].type == "contradicted"


def test_trigger_priority_order_uncovered_contradicted_single_source():
    """5. Trigger priority order is uncovered, then contradicted, then single_source."""
    report = VerificationReport(
        claims=[
            _make_claim("Single 1", "sq1", "single_source", supporting_ids=["E1"], note="One source"),
            _make_claim("Conflict 1", "sq2", "contradicted", supporting_ids=["E2"], contradicting_ids=["E3"], note="Conflict"),
            _make_claim("Single 2", "sq1", "single_source", supporting_ids=["E4"], note="One source"),
        ],
        conflicts=["Conflict"],
        uncovered_sub_queries=["sq3"],
        overall_reliability="low",
        summary="Mixed.",
    )
    triggers = extract_triggers(report, ["sq1", "sq2", "sq3"])
    assert [t.type for t in triggers] == [
        "uncovered",
        "contradicted",
        "single_source",
        "single_source",
    ]


def test_single_source_at_or_below_threshold_does_not_loop_but_kept_in_unresolved():
    """6. Single_source share <= 0.5 does not loop, and single_source claims stay in unresolved_issues."""
    report = VerificationReport(
        claims=[
            _make_claim("Consistent claim", "sq1", "consistent"),
            _make_claim("Single source claim", "sq2", "single_source", supporting_ids=["E3"], note="Only 1 domain"),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="50% single_source.",
    )
    assert extract_triggers(report, ["sq1", "sq2"]) == []

    out = sufficiency_check(_state_with(report), clock=lambda: 100.0)
    assert out["stop_reason"] == "sufficient"
    assert len(out["unresolved_issues"]) == 1
    assert out["unresolved_issues"][0].type == "single_source"
    assert out["unresolved_issues"][0].sub_query == "sq2"
    assert out["unresolved_issues"][0].evidence_ids == ["E3"]


def test_single_source_above_threshold_triggers_loop():
    """7. Single_source share > 0.5 triggers a loop."""
    report = VerificationReport(
        claims=[
            _make_claim("Consistent", "sq1", "consistent"),
            _make_claim("Single 1", "sq2", "single_source", supporting_ids=["E3"], note="1 domain"),
            _make_claim("Single 2", "sq2", "single_source", supporting_ids=["E4"], note="1 domain"),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="66% single_source.",
    )
    triggers = extract_triggers(report, ["sq1", "sq2"])
    assert [t.type for t in triggers] == ["single_source", "single_source"]

    out = sufficiency_check(_state_with(report, iteration_count=0), clock=lambda: 100.0)
    assert out["stop_reason"] is None


def test_zero_claims_no_division_error_and_low_reliability_marks_all_uncovered():
    """8. Zero claims causes no ZeroDivisionError; low/unverified zero claims marks all original sub-queries uncovered."""
    high_empty = VerificationReport(
        claims=[],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="Empty high.",
    )
    assert extract_triggers(high_empty, ["sq1", "sq2"]) == []

    low_empty = VerificationReport(
        claims=[],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="No valid claims.",
    )
    triggers = extract_triggers(low_empty, ["sq1", "sq2"])
    assert [(t.type, t.sub_query) for t in triggers] == [
        ("uncovered", "sq1"),
        ("uncovered", "sq2"),
    ]
    unresolved = build_unresolved_issues(low_empty, ["sq1", "sq2"])
    assert [(u.type, u.sub_query) for u in unresolved] == [
        ("uncovered", "sq1"),
        ("uncovered", "sq2"),
    ]


def test_missing_or_none_verification_report_raises():
    """9. Missing or None verification_report raises a clear ValueError."""
    with pytest.raises(ValueError, match="verification_report"):
        sufficiency_check(_state_with(None))

    no_key_state = create_initial_state("Test")
    del no_key_state["verification_report"]  # type: ignore[misc]
    with pytest.raises(ValueError, match="verification_report"):
        sufficiency_check(no_key_state)


def test_unverified_at_iteration_0_continues_and_at_iteration_1_stops_even_at_max():
    """10. unverified at iter 0 continues; at iter >= 1 stops as unverified_after_retry (empty or non-empty store, even at MAX)."""
    report = VerificationReport(
        claims=[],
        conflicts=[],
        uncovered_sub_queries=["sq1", "sq2"],
        overall_reliability="unverified",
        summary="Unverified.",
    )
    out0 = sufficiency_check(_state_with(report, iteration_count=0), clock=lambda: 10.0)
    assert out0["stop_reason"] is None

    for store in ([], [_make_evidence_item("E1")]):
        out1 = sufficiency_check(
            _state_with(
                report,
                iteration_count=1,
                last_changed_count=1,
                trigger_fingerprints=["contradicted:sq1"],
                loop_started_at=5.0,
                evidence_store=store,
            ),
            clock=lambda: 10.0,
        )
        assert out1["stop_reason"] == "unverified_after_retry"
        assert len(out1["unresolved_issues"]) == 2

    out_max = sufficiency_check(
        _state_with(
            report,
            iteration_count=MAX_ITERATIONS,
            last_changed_count=1,
            trigger_fingerprints=["contradicted:sq1"],
            loop_started_at=5.0,
            evidence_store=[_make_evidence_item("E1")],
        ),
        clock=lambda: 10.0,
    )
    assert out_max["stop_reason"] == "unverified_after_retry"


def test_last_changed_count_zero_at_iteration_1_stops_no_new_evidence():
    """11. last_changed_count == 0 at iteration_count >= 1 stops with 'no_new_evidence'."""
    report = VerificationReport(
        claims=[_make_claim("Conflict", "sq1", "contradicted", supporting_ids=["E1"], contradicting_ids=["E2"])],
        conflicts=["Conflict"],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="Conflict.",
    )
    out = sufficiency_check(
        _state_with(
            report,
            iteration_count=1,
            last_changed_count=0,
            trigger_fingerprints=["uncovered:sq2"],
            loop_started_at=5.0,
        ),
        clock=lambda: 10.0,
    )
    assert out["stop_reason"] == "no_new_evidence"
    assert len(out["unresolved_issues"]) == 1


def test_fingerprint_stability_and_no_progress_at_max_1_and_max_2(monkeypatch):
    """12 & 13. Fingerprint ignores wording/notes/IDs, is order/case invariant, sensitive to type/sub_query, compared before append."""
    r_a = VerificationReport(
        claims=[
            _make_claim("Word A", "SQ1", "contradicted", supporting_ids=["E1"], contradicting_ids=["E2"], note="Note A"),
        ],
        conflicts=["c1"],
        uncovered_sub_queries=["  SQ2  "],
        overall_reliability="low",
        summary="s1",
    )
    r_b = VerificationReport(
        claims=[
            _make_claim("Completely different wording", "  sq1 ", "contradicted", supporting_ids=["E9"], contradicting_ids=["E10"], note="Different note"),
        ],
        conflicts=["c2"],
        uncovered_sub_queries=["sq2"],
        overall_reliability="low",
        summary="s2",
    )
    fp_a = compute_trigger_fingerprint(extract_triggers(r_a, ["SQ1", "SQ2"]))
    fp_b = compute_trigger_fingerprint(extract_triggers(r_b, ["sq1", "sq2"]))
    assert fp_a == fp_b

    # Reordering claims and uncovered_sub_queries with mixed casing produces identical fingerprint
    r_order1 = VerificationReport(
        claims=[
            _make_claim("First", "SQ1", "contradicted", supporting_ids=["E1"], contradicting_ids=["E2"]),
            _make_claim("Second", "SQ2", "contradicted", supporting_ids=["E3"], contradicting_ids=["E4"]),
        ],
        conflicts=[],
        uncovered_sub_queries=["SQ3", "SQ4"],
        overall_reliability="low",
        summary="s1",
    )
    r_order2 = VerificationReport(
        claims=[
            _make_claim("Renamed second", "sq2 ", "contradicted", supporting_ids=["E9"], contradicting_ids=["E8"]),
            _make_claim("Renamed first", " sq1", "contradicted", supporting_ids=["E7"], contradicting_ids=["E6"]),
        ],
        conflicts=[],
        uncovered_sub_queries=["sq4", " sq3 "],
        overall_reliability="low",
        summary="s2",
    )
    assert compute_trigger_fingerprint(
        extract_triggers(r_order1, ["SQ1", "SQ2", "SQ3", "SQ4"])
    ) == compute_trigger_fingerprint(
        extract_triggers(r_order2, ["sq1", "sq2", "sq3", "sq4"])
    )

    # Different sub_query changes fingerprint
    r_diff_sq = VerificationReport(
        claims=[_make_claim("Word", "sq3", "contradicted", supporting_ids=["E1"], contradicting_ids=["E2"])],
        conflicts=[],
        uncovered_sub_queries=["sq2"],
        overall_reliability="low",
        summary="s3",
    )
    assert compute_trigger_fingerprint(extract_triggers(r_diff_sq, ["sq1", "sq2", "sq3"])) != fp_a

    # A second problem of the same type on the same sub_query keeps the fingerprint (sub-query sets)
    r_more = VerificationReport(
        claims=[
            _make_claim("W1", "sq1", "contradicted", supporting_ids=["E1"], contradicting_ids=["E2"]),
            _make_claim("W2", "sq1", "contradicted", supporting_ids=["E3"], contradicting_ids=["E4"]),
        ],
        conflicts=[],
        uncovered_sub_queries=["sq2"],
        overall_reliability="low",
        summary="s4",
    )
    assert compute_trigger_fingerprint(extract_triggers(r_more, ["sq1", "sq2"])) == fp_a

    # Iteration 0 stores fingerprint without self-matching
    out0 = sufficiency_check(_state_with(r_a, sub_queries=["SQ1", "SQ2"], iteration_count=0), clock=lambda: 10.0)
    assert out0["stop_reason"] is None
    assert out0["trigger_fingerprints"] == [fp_a]

    # Iteration 1 with same fingerprint stops as no_progress under MAX_ITERATIONS=2 and MAX_ITERATIONS=1
    for max_it in (2, 1):
        monkeypatch.setattr(refinement_config, "MAX_ITERATIONS", max_it)
        out1 = sufficiency_check(
            _state_with(
                r_b,
                sub_queries=["sq1", "sq2"],
                iteration_count=1,
                last_changed_count=2,
                trigger_fingerprints=out0["trigger_fingerprints"],
                loop_started_at=10.0,
            ),
            clock=lambda: 15.0,
        )
        assert out1["stop_reason"] == "no_progress"
        assert len(out1["trigger_fingerprints"]) == 2
        assert len(out1["unresolved_issues"]) == 2


def test_wall_clock_budget_and_loop_started_at_set_once():
    """14. Injected clock past budget stops with time_budget_exhausted; under budget continues; loop_started_at set once."""
    report = VerificationReport(
        claims=[_make_claim("Conflict", "sq1", "contradicted", supporting_ids=["E1"], contradicting_ids=["E2"])],
        conflicts=["Conflict"],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="Conflict.",
    )
    # First call sets loop_started_at = 1000.0
    out0 = sufficiency_check(_state_with(report, iteration_count=0), clock=lambda: 1000.0)
    assert out0["loop_started_at"] == 1000.0
    assert out0["stop_reason"] is None

    # Second call under budget preserves loop_started_at = 1000.0 and continues
    out_under = sufficiency_check(
        _state_with(
            report,
            iteration_count=1,
            last_changed_count=1,
            trigger_fingerprints=["uncovered:sq2"],
            loop_started_at=out0["loop_started_at"],
        ),
        clock=lambda: 1000.0 + REFINEMENT_TIME_BUDGET_S - 0.1,
    )
    assert out_under["loop_started_at"] == 1000.0
    assert out_under["stop_reason"] is None

    # Call at or past budget stops with time_budget_exhausted and still preserves loop_started_at
    out_over = sufficiency_check(
        _state_with(
            report,
            iteration_count=1,
            last_changed_count=1,
            trigger_fingerprints=["uncovered:sq2"],
            loop_started_at=out0["loop_started_at"],
        ),
        clock=lambda: 1000.0 + REFINEMENT_TIME_BUDGET_S,
    )
    assert out_over["loop_started_at"] == 1000.0
    assert out_over["stop_reason"] == "time_budget_exhausted"
    assert len(out_over["unresolved_issues"]) == 1


def test_conflicts_without_contradicted_claims_emits_warning_code():
    """Conflict prose without a contradicted claim is diagnostic, while coherent reports are quiet."""
    mismatch = VerificationReport(
        claims=[_make_claim("One source", "sq1", "single_source")],
        conflicts=["Two pages differ"], uncovered_sub_queries=[],
        overall_reliability="low", summary="Disagreement unclear.",
    )
    real_contradiction = VerificationReport(
        claims=[_make_claim("Disagreement", "sq1", "contradicted", supporting_ids=["E1"], contradicting_ids=["E2"])],
        conflicts=["Sources disagree"], uncovered_sub_queries=[],
        overall_reliability="low", summary="Conflict.",
    )
    assert verification_warnings_for(mismatch) == ["conflicts_without_contradicted_claims"]
    assert verification_warnings_for(real_contradiction) == []
    assert verification_warnings_for(None) == []


def test_models_and_config_import_without_nodes_cycle_and_recursion_limit_scales(monkeypatch):
    """17. refinement_models and refinement_config have no nodes/ imports and scale recursion_limit."""
    pkg_dir = Path(__file__).resolve().parent.parent
    for filename in ("refinement_models.py", "refinement_config.py"):
        tree = ast.parse((pkg_dir / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "nodes" not in alias.name.split("."), f"{filename} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "nodes" not in mod.split("."), f"{filename} imports from {mod}"

    code = (
        "import research_agent.refinement_models; "
        "import research_agent.refinement_config; "
        "import research_agent.state; "
        "import research_agent.graph"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert proc.returncode == 0

    limit_2 = get_recursion_limit(2)
    limit_4 = get_recursion_limit(4)
    assert limit_4 - limit_2 == 8

    monkeypatch.setattr(refinement_config, "MAX_ITERATIONS", 3)
    assert get_recursion_limit() == get_recursion_limit(3)


def _snapshot(claim: Claim) -> dict[str, object]:
    return {
        "claim": claim.claim,
        "sub_query": claim.sub_query,
        "status": claim.status,
        "cited_ids": sorted([*claim.supporting_ids, *claim.contradicting_ids]),
    }


def test_report_score_is_uncovered_then_single_source_share_then_consistent_count():
    first = VerificationReport(
        claims=[_make_claim("Conflict", "sq1", "contradicted"), _make_claim("Fact", "sq2")],
        conflicts=["Conflict"], uncovered_sub_queries=[], overall_reliability="medium", summary="a",
    )
    tie_break = VerificationReport(
        claims=[_make_claim("Fact 1", "sq1"), _make_claim("Fact 2", "sq2")],
        conflicts=[], uncovered_sub_queries=["sq3"], overall_reliability="high", summary="b",
    )
    # The contradiction in `first` is not part of the key.
    assert score_report(first, ["sq1", "sq2"]) == (0, 0.0, -1)
    assert score_report(tie_break, ["sq1", "sq2", "sq3"]) == (1, 0.0, -2)
    # The first tuple is better because uncovered coverage is the primary criterion.
    assert score_report(first, ["sq1", "sq2"]) < score_report(
        tie_break, ["sq1", "sq2", "sq3"]
    )


def test_score_prefers_fewer_uncovered_even_with_more_single_source_claims():
    before = VerificationReport(
        claims=[_make_claim("A", "sq1", "single_source", ["E1"]),
                _make_claim("B", "sq1", "single_source", ["E2"])],
        conflicts=[], uncovered_sub_queries=["sq2"], overall_reliability="low", summary="before",
    )
    after = VerificationReport(
        claims=[_make_claim(f"S{i}", "sq1", "single_source", ["E1"]) for i in range(6)],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="medium", summary="after",
    )
    assert score_report(after, ["sq1", "sq2"]) < score_report(before, ["sq1", "sq2"])


def test_score_breaks_remaining_ties_by_single_source_share_then_consistency():
    one_consistent = VerificationReport(
        claims=[_make_claim("C1", "sq1", "consistent", ["E1", "E2"])],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="low", summary="one",
    )
    more_consistent = VerificationReport(
        claims=[
            _make_claim("C1", "sq1", "consistent", ["E1", "E2"]),
            _make_claim("C2", "sq1", "consistent", ["E1", "E2"]),
            *[_make_claim(f"S{i}", "sq1", "single_source", ["E1"]) for i in range(5)],
        ],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="low", summary="more",
    )
    fewer_single = VerificationReport(
        claims=[
            _make_claim("C1", "sq1", "consistent", ["E1", "E2"]),
            _make_claim("C2", "sq1", "consistent", ["E1", "E2"]),
            _make_claim("S1", "sq1", "single_source", ["E1"]),
        ],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="low", summary="fewer",
    )
    two_consistent = one_consistent.model_copy(update={"claims": more_consistent.claims[:2]})
    # Single-source shares: one_consistent 0, fewer_single 1/3, more_consistent 5/7.
    assert score_report(one_consistent, ["sq1"]) < score_report(fewer_single, ["sq1"])
    assert score_report(fewer_single, ["sq1"]) < score_report(more_consistent, ["sq1"])
    # Equal shares: more consistent claims win.
    assert score_report(two_consistent, ["sq1"]) < score_report(one_consistent, ["sq1"])


def test_equal_report_tuple_keeps_later_report_and_mentions_tie_in_caveat():
    report = VerificationReport(
        claims=[_make_claim("Consistent fact", "sq1", "consistent", ["E1", "E2"])],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="high", summary="same score",
    )
    first = sufficiency_check(_state_with(report), clock=lambda: 10.0)
    later = sufficiency_check(
        {**first, "verification_report": report, "iteration_count": 1},
        clock=lambda: 11.0,
    )
    assert later["best_report"] == report
    assert later["best_report_iteration"] == 1
    assert later["best_report_tie_break_applied"] is True
    assert "later report from round 1" in later["verification_report_caveat"]


def test_primary_single_source_is_excluded_but_primary_contradiction_is_not():
    primary_single = _make_claim("IEA reports value", "sq1", "single_source", ["E1"])
    primary_single = primary_single.model_copy(update={"primary_item_id": "E1"})
    primary_contradiction = _make_claim("IEA reports contested value", "sq1", "contradicted", ["E1"], ["E2"])
    primary_contradiction = primary_contradiction.model_copy(update={"primary_item_id": "E1"})
    report = VerificationReport(
        claims=[primary_single, primary_contradiction], conflicts=["disagreement"],
        uncovered_sub_queries=[], overall_reliability="low", summary="mixed",
    )
    assert [issue.type for issue in build_unresolved_issues(report, ["sq1"])] == ["contradicted"]
    assert [issue.type for issue in extract_triggers(report, ["sq1"])] == ["contradicted"]
    assert report_regression_components(report, ["sq1"]) == (0, 1)
    assert score_report(report, ["sq1"]) == (0, 0.0, 0)


def test_vanished_contradiction_remains_open_across_rounds():
    contradicted = _make_claim("Contested metric", "sq1", "contradicted", ["E1"], ["E2"])
    consistent = _make_claim("Corroborated metric", "sq2", "consistent", ["E1", "E2"])
    history = [
        {
            "iteration": 1,
            "claims_before": [_snapshot(contradicted)],
            "claims_after": [_snapshot(consistent)],
        },
        {
            "iteration": 2,
            "claims_before": [_snapshot(consistent)],
            "claims_after": [_snapshot(consistent)],
        },
    ]
    report = VerificationReport(
        claims=[consistent], conflicts=[], uncovered_sub_queries=[],
        overall_reliability="high", summary="The old disputed claim disappeared.",
    )
    dropped = dropped_contradicted_claims(history, through_iteration=2)
    assert [claim["claim"] for claim in dropped] == ["Contested metric"]
    assert count_open_issues_with_history(report, ["sq1", "sq2"], history, 2) == 1
    assert len(extract_triggers(report, ["sq1", "sq2"], dropped)) == 1


def test_regressed_gate_restores_best_report_and_keeps_cited_ids_in_store():
    baseline = VerificationReport(
        claims=[_make_claim("Stable fact", "sq2", "consistent", ["E1", "E2"])],
        conflicts=[], uncovered_sub_queries=[],
        overall_reliability="high", summary="Best so far.",
    )
    candidate = VerificationReport(
        claims=[_make_claim("Stable fact", "sq2", "consistent", ["E1", "E2"])],
        conflicts=[], uncovered_sub_queries=["sq1"],
        overall_reliability="medium", summary="Less coverage than before.",
    )
    first_state = sufficiency_check(
        _state_with(baseline, evidence_store=[_make_evidence_item("E1"), _make_evidence_item("E2")]),
        clock=lambda: 10.0,
    )
    history = [{
        "iteration": 1,
        "open_issues_before": 0,
        "uncovered_count_before": 0,
        "contradicted_count_before": 0,
        "uncovered_count_after": 1,
        "contradicted_count_after": 0,
        "claims_before": [_snapshot(claim) for claim in baseline.claims],
        "claims_after": [_snapshot(claim) for claim in candidate.claims],
    }]
    state = {
        **first_state,
        "verification_report": candidate,
        "iteration_count": 1,
        "last_changed_count": 1,
        "trigger_fingerprints": ["uncovered:other"],
        "refinement_history": history,
    }

    out = sufficiency_check(state, clock=lambda: 11.0)
    assert out["stop_reason"] == "regressed"
    assert out["verification_report"] == baseline
    assert out["best_report"] == baseline
    assert out["best_report_iteration"] == 0
    assert "round 0" in out["verification_report_caveat"]
    assert "uncovered sub-queries rose from 0 to 1" in out["verification_report_caveat"]
    store_ids = {item.id for item in out["evidence_store"]}
    assert all(
        evidence_id in store_ids
        for claim in out["verification_report"].claims
        for evidence_id in [*claim.supporting_ids, *claim.contradicting_ids]
    )
    assert out["unresolved_issues"] == []


def test_improving_report_updates_best_without_regression():
    baseline = VerificationReport(
        claims=[_make_claim("Contested", "sq1", "contradicted", ["E1"], ["E2"])],
        conflicts=["Contested"], uncovered_sub_queries=[], overall_reliability="low", summary="Before.",
    )
    improved = VerificationReport(
        claims=[
            _make_claim("Contested", "sq1", "contradicted", ["E1"], ["E2"]),
            _make_claim("Added corroborated fact", "sq2", "consistent", ["E1", "E2"]),
        ],
        conflicts=["Contested"], uncovered_sub_queries=[], overall_reliability="high", summary="Improved.",
    )
    first = sufficiency_check(_state_with(baseline), clock=lambda: 10.0)
    current = {
        **first,
        "verification_report": improved,
        "iteration_count": 1,
        "last_changed_count": 1,
        "trigger_fingerprints": ["uncovered:other"],
        "refinement_history": [{
            "iteration": 1, "open_issues_before": 1,
            "uncovered_count_before": 0, "contradicted_count_before": 1,
            "uncovered_count_after": 0, "contradicted_count_after": 1,
            "claims_before": [_snapshot(claim) for claim in baseline.claims],
            "claims_after": [_snapshot(claim) for claim in improved.claims],
        }],
    }
    out = sufficiency_check(current, clock=lambda: 11.0)
    assert out["stop_reason"] is None
    assert out["verification_report"] == improved
    assert out["best_report"] == improved
    assert out["best_report_iteration"] == 1


def test_ev_coverage_gain_with_more_single_source_claims_is_not_regression_and_wins():
    before = VerificationReport(
        claims=[_make_claim(f"Old {i}", "sq1", "single_source", ["E1"]) for i in range(2)],
        conflicts=[], uncovered_sub_queries=["sq1"], overall_reliability="low", summary="before",
    )
    after = VerificationReport(
        claims=[_make_claim(f"New {i}", "sq1", "single_source", ["E1"]) for i in range(6)],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="medium", summary="after",
    )
    first = sufficiency_check(_state_with(before), clock=lambda: 10.0)
    current = {
        **first,
        "verification_report": after,
        "iteration_count": 1,
        "last_changed_count": 1,
        "trigger_fingerprints": ["uncovered:sq1"],
        "refinement_history": [{
            "iteration": 1,
            "uncovered_count_before": 1,
            "contradicted_count_before": 0,
            "uncovered_count_after": 0,
            "contradicted_count_after": 0,
            "claims_before": [_snapshot(claim) for claim in before.claims],
            "claims_after": [_snapshot(claim) for claim in after.claims],
        }],
    }
    out = sufficiency_check(current, clock=lambda: 11.0)
    assert out["stop_reason"] != "regressed"
    assert out["best_report"] == after
    assert out["best_report_iteration"] == 1


@pytest.mark.parametrize(
    ("new_issue", "expected_stop"), [("contradicted", None), ("uncovered", "regressed")]
)
def test_new_uncovered_subquery_is_regression_but_new_contradiction_is_not(new_issue, expected_stop):
    baseline = VerificationReport(
        claims=[_make_claim("Stable", "sq1", "consistent", ["E1", "E2"])],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="high", summary="before",
    )
    new_claims = [_make_claim("Stable", "sq1", "consistent", ["E1", "E2"])]
    uncovered = []
    if new_issue == "contradicted":
        new_claims.append(_make_claim("Conflict", "sq2", "contradicted", ["E1"], ["E2"]))
    else:
        uncovered = ["sq2"]
    candidate = VerificationReport(
        claims=new_claims, conflicts=["Conflict"] if new_issue == "contradicted" else [],
        uncovered_sub_queries=uncovered, overall_reliability="low", summary="worse",
    )
    first = sufficiency_check(_state_with(baseline), clock=lambda: 10.0)
    current = {
        **first, "verification_report": candidate, "iteration_count": 1,
        "last_changed_count": 1, "trigger_fingerprints": ["first"],
        "refinement_history": [{
            "iteration": 1, "uncovered_count_before": 0, "contradicted_count_before": 0,
            "uncovered_count_after": len(uncovered),
            "contradicted_count_after": int(new_issue == "contradicted"),
            "claims_before": [_snapshot(claim) for claim in baseline.claims],
            "claims_after": [_snapshot(claim) for claim in candidate.claims],
        }],
    }
    out = sufficiency_check(current, clock=lambda: 11.0)
    assert out["stop_reason"] == expected_stop
    # The tied report with the new contradiction wins; the less covered report does not.
    assert out["best_report"] == (candidate if new_issue == "contradicted" else baseline)


def _run_two_gates(before, after, sub_queries=None):
    """Evaluate the gate on a first report, then on the report from refinement round 1."""
    sub_queries = sub_queries or ["sq1", "sq2"]
    first = sufficiency_check(_state_with(before, sub_queries=sub_queries), clock=lambda: 10.0)
    history = [{
        "iteration": 1,
        "claims_before": [_snapshot(claim) for claim in before.claims],
        "claims_after": [_snapshot(claim) for claim in after.claims],
    }]
    before_counts = report_regression_components(before, sub_queries)
    after_counts = report_regression_components(after, sub_queries, history, through_iteration=1)
    history[0].update({
        "uncovered_count_before": before_counts[0],
        "contradicted_count_before": before_counts[1],
        "uncovered_count_after": after_counts[0],
        "contradicted_count_after": after_counts[1],
    })
    second = sufficiency_check(
        {
            **first,
            "verification_report": after,
            "iteration_count": 1,
            "last_changed_count": 1,
            "refinement_history": history,
        },
        clock=lambda: 11.0,
    )
    return first, second


def _report(claims, uncovered=(), reliability="low"):
    return VerificationReport(
        claims=claims, conflicts=[], uncovered_sub_queries=list(uncovered),
        overall_reliability=reliability, summary="s",
    )


def test_reworded_and_resolved_contradiction_is_not_carried():
    """New wording and new cited IDs: the sub-query has no contradicted claim, so it is resolved."""
    before = _report([_make_claim("Sales were 14M", "sq1", "contradicted", ["E1"], ["E2"])])
    after = _report([_make_claim("About 17M units sold", " SQ1 ", "consistent", ["E3", "E4"])], reliability="high")
    _, second = _run_two_gates(before, after)
    assert dropped_contradicted_claims(second["refinement_history"], 1) == []
    assert second["stop_reason"] == "sufficient"
    assert second["unresolved_issues"] == []


def test_reworded_and_still_contradicted_is_counted_once():
    """New wording and new cited IDs, still contradicted: one open contradiction, not a regression."""
    before = _report([_make_claim("Sales were 14M", "sq1", "contradicted", ["E1"], ["E2"])])
    after = _report([_make_claim("About 17M units sold", "sq1", "contradicted", ["E3"], ["E4"])])
    _, second = _run_two_gates(before, after)
    history = second["refinement_history"]
    assert report_regression_components(after, ["sq1", "sq2"], history, 1) == (0, 1)
    assert count_open_issues_with_history(after, ["sq1", "sq2"], history, 1) == 1
    assert second["stop_reason"] == "no_progress"
    assert [i.target for i in second["unresolved_issues"] if i.type == "contradicted"] == ["About 17M units sold"]


def test_vanished_contradiction_is_labelled_not_reverified():
    """No claims at all for the sub-query: keep it open, but do not call it still contradicted."""
    before = _report([_make_claim("Sales were 14M", "sq1", "contradicted", ["E1"], ["E2"])])
    after = _report([_make_claim("Other fact", "sq2", "consistent", ["E3", "E4"])])
    _, second = _run_two_gates(before, after)
    assert [i.detail for i in second["unresolved_issues"]] == ["contradiction not re-verified"]


def test_sufficient_stop_records_current_report_as_best():
    """A sufficient report is the one shown, even if an earlier report has a better score."""
    before = _report([
        _make_claim("Fact A", "sq1"), _make_claim("Fact B", "sq2"),
        _make_claim("Contested", "sq2", "contradicted", ["E1"], ["E2"]),
    ])
    after = _report([_make_claim("Fact A", "sq2")], reliability="high")
    _, second = _run_two_gates(before, after)
    assert second["stop_reason"] == "sufficient"
    assert second["verification_report"] == after
    assert second["best_report"] == after
    assert second["best_report_iteration"] == 1


def _worse_second_round():
    """Round 0 covers both sub-queries; round 1 loses sq2 and finds a new conflict on sq1."""
    before = _report([
        _make_claim("Stable fact", "sq1"),
        _make_claim("Old conflict", "sq2", "contradicted", ["E1"], ["E2"]),
    ])
    after = _report(
        [_make_claim("New conflict", "sq1", "contradicted", ["E3"], ["E4"], note="3 vs 4")],
        uncovered=["sq2"],
    )
    return before, after


def test_restored_report_carries_conflicts_from_discarded_report():
    before, after = _worse_second_round()
    _, out = _run_two_gates(before, after)
    assert out["stop_reason"] == "regressed"
    assert out["verification_report"] == before
    assert out["discarded_verification_report"] == after
    assert [(c.type, c.sub_query, c.target, c.detail, c.evidence_ids) for c in out["carried_conflicts"]] == [
        ("contradicted", "sq1", "New conflict", "from round 1, not in the restored report", ["E3", "E4"]),
    ]
    assert out["carried_conflicts"][0] in out["unresolved_issues"]
    assert [i.target for i in out["unresolved_issues"]] == ["Old conflict", "New conflict"]


def test_conflict_identical_to_restored_report_is_not_carried_twice():
    before, after = _worse_second_round()
    after.claims.append(_make_claim("old  CONFLICT", "sq2", "contradicted", ["E1"], ["E2"]))
    _, out = _run_two_gates(before, after)
    assert out["verification_report"] == before
    assert [c.target for c in out["carried_conflicts"]] == ["New conflict"]


def test_no_discarded_report_when_latest_report_is_kept():
    contested = _report([_make_claim("Conflict", "sq1", "contradicted", ["E1"], ["E2"])])
    _, out = _run_two_gates(contested, contested)
    assert out["stop_reason"] == "no_progress"
    assert out["discarded_verification_report"] is None
    assert out["carried_conflicts"] == []


def test_conflict_unverified_in_latest_discarded_round_is_still_carried():
    """A conflict found in round 1 and not re-verified in round 2 survives restoring round 0."""
    before, middle = _worse_second_round()
    _, state = _run_two_gates(before, middle)
    last = _report([], uncovered=["sq1", "sq2"])
    history = [*state["refinement_history"], {
        "iteration": 2,
        "claims_before": [_snapshot(c) for c in middle.claims],
        "claims_after": [],
    }]
    out = finalize_refinement_stop(
        {**state, "verification_report": last, "iteration_count": 2, "refinement_history": history},
        "budget_exhausted",
    )
    assert out["discarded_verification_report"] == last
    assert [(c.target, c.detail) for c in out["carried_conflicts"]] == [
        ("New conflict", "contradiction not re-verified"),
    ]
