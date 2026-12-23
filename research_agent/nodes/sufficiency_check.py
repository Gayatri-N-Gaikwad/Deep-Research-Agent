"""Stage 7a Sufficiency Gate node and pure helper functions (no LLM)."""

import logging
import re
import time
from typing import Any, Callable, Optional, Sequence

from research_agent import refinement_config
from research_agent.evidence_models import Claim, VerificationReport
from research_agent.refinement_models import UnresolvedIssue
from research_agent.state import ResearchState

logger = logging.getLogger(__name__)


def _coerce_report(report: VerificationReport | dict) -> VerificationReport:
    """Validate or coerce a verification_report dict into a VerificationReport."""
    if isinstance(report, VerificationReport):
        return report
    if isinstance(report, dict):
        return VerificationReport(**report)
    raise ValueError(f"Invalid verification_report type: {type(report).__name__}")


def _effective_uncovered_sub_queries(
    report: VerificationReport,
    original_sub_queries: Sequence[str],
) -> list[str]:
    """Return uncovered sub-queries, treating zero low/unverified claims as all uncovered."""
    uncovered = list(dict.fromkeys(report.uncovered_sub_queries))
    if not report.claims and report.overall_reliability in ("low", "unverified"):
        uncovered = list(dict.fromkeys([*uncovered, *original_sub_queries]))
    return uncovered


def _claim_to_issue(claim: Claim) -> UnresolvedIssue:
    """Convert a contradicted or single_source Claim into an UnresolvedIssue."""
    evidence_ids = list(
        dict.fromkeys([*claim.supporting_ids, *claim.contradicting_ids])
    )
    return UnresolvedIssue(
        type=claim.status,  # type: ignore[arg-type]
        sub_query=claim.sub_query,
        target=claim.claim,
        detail=claim.note,
        evidence_ids=evidence_ids,
    )


def _is_valid_primary_single_source(claim: Claim) -> bool:
    """Primary attribution exempts only a single_source claim with a cited ID."""
    return (
        claim.status == "single_source"
        and claim.primary_item_id is not None
        and claim.primary_item_id in claim.supporting_ids
    )


def extract_triggers(
    report: VerificationReport | dict,
    original_sub_queries: Sequence[str],
    dropped_contradicted_claims: Sequence[dict[str, Any]] = (),
) -> list[UnresolvedIssue]:
    """Extract looping triggers in priority order: uncovered, contradicted, single_source.

    - uncovered: every sub-query in uncovered_sub_queries (plus all original_sub_queries
      when there are zero claims and reliability is 'low' or 'unverified').
    - contradicted: every claim with status 'contradicted'.
    - single_source: every 'single_source' claim only when single_source share
      strictly exceeds SINGLE_SOURCE_THRESHOLD.
    """
    parsed = _coerce_report(report)
    triggers: list[UnresolvedIssue] = []

    for sq in _effective_uncovered_sub_queries(parsed, original_sub_queries):
        triggers.append(
            UnresolvedIssue(
                type="uncovered",
                sub_query=sq,
                target=sq,
                detail="Uncovered sub-query.",
                evidence_ids=[],
            )
        )

    for claim in parsed.claims:
        if claim.status == "contradicted":
            triggers.append(_claim_to_issue(claim))

    eligible_claims = [c for c in parsed.claims if not _is_valid_primary_single_source(c)]
    total_claims = len(eligible_claims)
    single_source_claims = [c for c in eligible_claims if c.status == "single_source"]
    single_source_share = (
        (len(single_source_claims) / total_claims) if total_claims > 0 else 0.0
    )

    if single_source_share > refinement_config.SINGLE_SOURCE_THRESHOLD:
        for claim in single_source_claims:
            triggers.append(_claim_to_issue(claim))

    for claim in dropped_contradicted_claims:
        triggers.append(
            UnresolvedIssue(
                type="contradicted",
                sub_query=str(claim.get("sub_query", "")),
                target=str(claim.get("claim", "Previously contradicted claim")),
                detail="Previously contradicted claim disappeared without resolution.",
                evidence_ids=list(claim.get("cited_ids", []) or []),
            )
        )

    return triggers


def compute_trigger_fingerprint(triggers: Sequence[UnresolvedIssue]) -> str:
    """Compute a stable fingerprint from (type, canonical sub-query) tuples.

    Ignores claim wording, notes, and cited IDs so LLM phrasing churn does not
    prevent no_progress detection. Keeps duplicate tuples so problem counts
    are preserved, and sorts after lowercasing/trimming for order/case invariance.
    """
    tuples = sorted(
        (trigger.type, trigger.sub_query.strip().lower())
        for trigger in triggers
    )
    return "|".join(f"{t_type}:{sub_q}" for t_type, sub_q in tuples)


def build_unresolved_issues(
    report: VerificationReport | dict,
    original_sub_queries: Sequence[str],
    dropped_contradicted_claims: Sequence[dict[str, Any]] = (),
) -> list[UnresolvedIssue]:
    """Return all open issues in the report regardless of the loop threshold.

    Includes uncovered sub-queries, contradicted claims, and non-primary
    single_source claims so Stage 8 Synthesis can hedge or flag gaps on stop.
    """
    parsed = _coerce_report(report)
    issues: list[UnresolvedIssue] = []

    for sq in _effective_uncovered_sub_queries(parsed, original_sub_queries):
        issues.append(
            UnresolvedIssue(
                type="uncovered",
                sub_query=sq,
                target=sq,
                detail="Uncovered sub-query.",
                evidence_ids=[],
            )
        )

    for claim in parsed.claims:
        if claim.status == "contradicted":
            issues.append(_claim_to_issue(claim))

    for claim in parsed.claims:
        if claim.status == "single_source" and not _is_valid_primary_single_source(claim):
            issues.append(_claim_to_issue(claim))

    for claim in dropped_contradicted_claims:
        issues.append(
            UnresolvedIssue(
                type="contradicted",
                sub_query=str(claim.get("sub_query", "")),
                target=str(claim.get("claim", "Previously contradicted claim")),
                detail="Contradicted claim disappeared from a later verification report; not resolved.",
                evidence_ids=list(claim.get("cited_ids", []) or []),
            )
        )

    return issues


def count_open_issues(
    report: VerificationReport | dict,
    original_sub_queries: Sequence[str] = (),
) -> int:
    """Count uncovered, contradicted, and non-primary single-source issues."""
    parsed = _coerce_report(report)
    uncovered_count = len(_effective_uncovered_sub_queries(parsed, original_sub_queries))
    claim_issues = sum(
        1 for claim in parsed.claims
        if claim.status == "contradicted"
        or (claim.status == "single_source" and not _is_valid_primary_single_source(claim))
    )
    return uncovered_count + claim_issues


def _snapshot_value(snapshot: Any, key: str, default: Any = None) -> Any:
    if isinstance(snapshot, dict):
        return snapshot.get(key, default)
    return getattr(snapshot, key, default)


def _snapshot_key(snapshot: Any) -> tuple[str, str]:
    normalize = lambda value: " ".join(str(value or "").split()).casefold()
    return (
        normalize(_snapshot_value(snapshot, "sub_query", "")),
        normalize(_snapshot_value(snapshot, "claim", "")),
    )


def _snapshot_reword_key(snapshot: Any) -> tuple[str, tuple[str, ...]]:
    normalize = lambda value: " ".join(str(value or "").split()).casefold()
    return (
        normalize(_snapshot_value(snapshot, "sub_query", "")),
        tuple(sorted(_snapshot_value(snapshot, "cited_ids", []) or [])),
    )


def _record_value(record: Any, key: str, default: Any = None) -> Any:
    return _snapshot_value(record, key, default)


def dropped_contradicted_claims(
    history: Sequence[Any],
    through_iteration: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Carry contradicted claims that vanished from reports until a later match resolves them."""
    ordered_records = sorted(
        (
            record for record in history
            if through_iteration is None
            or int(_record_value(record, "iteration", 0) or 0) <= through_iteration
        ),
        key=lambda record: int(_record_value(record, "iteration", 0) or 0),
    )
    if not ordered_records:
        return []

    first_before = list(_record_value(ordered_records[0], "claims_before", []) or [])
    tracked: dict[tuple[str, str], dict[str, Any]] = {}
    for snapshot in first_before:
        if _snapshot_value(snapshot, "status") == "contradicted":
            tracked[_snapshot_key(snapshot)] = dict(snapshot) if isinstance(snapshot, dict) else {
                "claim": _snapshot_value(snapshot, "claim", ""),
                "sub_query": _snapshot_value(snapshot, "sub_query", ""),
                "status": _snapshot_value(snapshot, "status", "contradicted"),
                "cited_ids": list(_snapshot_value(snapshot, "cited_ids", []) or []),
            }

    for record in ordered_records:
        after = list(_record_value(record, "claims_after", []) or [])
        after_keys = {_snapshot_key(snapshot): snapshot for snapshot in after}
        after_reword_groups: dict[tuple[str, tuple[str, ...]], list[Any]] = {}
        for snapshot in after:
            after_reword_groups.setdefault(_snapshot_reword_key(snapshot), []).append(snapshot)

        updated: dict[tuple[str, str], dict[str, Any]] = {}
        for old_key, old_snapshot in tracked.items():
            matched = after_keys.get(old_key)
            if matched is None:
                reword_group = after_reword_groups.get(_snapshot_reword_key(old_snapshot), [])
                if len(reword_group) == 1:
                    matched = reword_group[0]
            if matched is not None:
                if _snapshot_value(matched, "status") == "contradicted":
                    updated[_snapshot_key(matched)] = dict(matched) if isinstance(matched, dict) else {
                        "claim": _snapshot_value(matched, "claim", ""),
                        "sub_query": _snapshot_value(matched, "sub_query", ""),
                        "status": "contradicted",
                        "cited_ids": list(_snapshot_value(matched, "cited_ids", []) or []),
                    }
                # A matching consistent or single-source claim replaces the prior contradiction.
                continue
            # Keep absent contradictions as open historical issues.
            updated[old_key] = old_snapshot

        for snapshot in after:
            if _snapshot_value(snapshot, "status") == "contradicted":
                normalized = dict(snapshot) if isinstance(snapshot, dict) else {
                    "claim": _snapshot_value(snapshot, "claim", ""),
                    "sub_query": _snapshot_value(snapshot, "sub_query", ""),
                    "status": "contradicted",
                    "cited_ids": list(_snapshot_value(snapshot, "cited_ids", []) or []),
                }
                updated[_snapshot_key(normalized)] = normalized
        tracked = updated

    current_claim_keys = {
        _snapshot_key(claim)
        for claim in (_record_value(ordered_records[-1], "claims_after", []) or [])
    }
    return [claim for key, claim in tracked.items() if key not in current_claim_keys]


def report_regression_components(
    report: VerificationReport | dict,
    original_sub_queries: Sequence[str],
    history: Sequence[Any] = (),
    through_iteration: Optional[int] = None,
) -> tuple[int, int]:
    """Return (uncovered, contradicted) counts, including carried contradictions."""
    parsed = _coerce_report(report)
    dropped = dropped_contradicted_claims(history, through_iteration=through_iteration)
    contradicted_count = sum(1 for claim in parsed.claims if claim.status == "contradicted")
    return (
        len(_effective_uncovered_sub_queries(parsed, original_sub_queries)),
        contradicted_count + len(dropped),
    )


def score_report(
    report: VerificationReport | dict,
    iteration: int,
    original_sub_queries: Sequence[str] = (),
    history: Sequence[Any] = (),
) -> tuple[int, int, int, int]:
    """Return a deterministic lower-is-better report score tuple."""
    parsed = _coerce_report(report)
    uncovered_count, contradicted_count = report_regression_components(
        parsed, original_sub_queries, history, through_iteration=iteration
    )
    consistent_count = sum(1 for claim in parsed.claims if claim.status == "consistent")
    nonprimary_single_source_count = sum(
        1 for claim in parsed.claims
        if claim.status == "single_source" and not _is_valid_primary_single_source(claim)
    )
    return (
        uncovered_count,
        contradicted_count,
        -consistent_count,
        nonprimary_single_source_count,
    )


def count_open_issues_with_history(
    report: VerificationReport | dict,
    original_sub_queries: Sequence[str],
    history: Sequence[Any],
    through_iteration: Optional[int] = None,
) -> int:
    parsed = _coerce_report(report)
    dropped = dropped_contradicted_claims(history, through_iteration)
    return count_open_issues(parsed, original_sub_queries) + len(dropped)


def finalize_refinement_stop(
    state: ResearchState,
    stop_reason: str,
) -> ResearchState:
    """Apply the shared final-report and unresolved-issue policy for every Stage 7 stop."""
    sub_queries = state.get("sub_queries", []) or []
    current_report = state.get("verification_report")
    report = current_report
    best_report = state.get("best_report")
    best_iteration = state.get("best_report_iteration")
    updates: dict[str, Any] = {"stop_reason": stop_reason}

    if stop_reason != "sufficient":
        if best_report is not None:
            report = best_report
        if report is not None:
            iteration = int(best_iteration if best_iteration is not None else state.get("iteration_count", 0) or 0)
            history = state.get("refinement_history", []) or []
            dropped = dropped_contradicted_claims(history, through_iteration=iteration)
            updates["verification_report"] = report
            updates["unresolved_issues"] = build_unresolved_issues(
                report, sub_queries, dropped_contradicted_claims=dropped
            )
            updates["verification_warnings"] = verification_warnings_for(report)
            source_components = report_regression_components(
                report, sub_queries, history, through_iteration=iteration
            )
            caveat = (
                f"Best verification report from round {iteration} restored after stop: {stop_reason}. "
                f"Its score components were uncovered={source_components[0]}, "
                f"contradicted={source_components[1]}."
            )
            if state.get("best_report_tie_break_applied"):
                caveat += " The later round was selected on an exact score tie."
            if stop_reason == "regressed" and history:
                last = history[-1]
                before_u = int(_record_value(last, "uncovered_count_before", 0) or 0)
                before_c = int(_record_value(last, "contradicted_count_before", 0) or 0)
                after_u = int(_record_value(last, "uncovered_count_after", 0) or 0)
                after_c = int(_record_value(last, "contradicted_count_after", 0) or 0)
                caveat += (
                    f" Regression check: uncovered+contradicted changed from "
                    f"{before_u}+{before_c}={before_u + before_c} to "
                    f"{after_u}+{after_c}={after_u + after_c}."
                )
            updates["verification_report_caveat"] = caveat
            updates["llm_reliability_rating"] = state.get("best_report_llm_rating")
        return {**state, **updates}

    if report is not None:
        updates["verification_report"] = report
        updates["unresolved_issues"] = build_unresolved_issues(report, sub_queries)
    if state.get("best_report_tie_break_applied") and best_iteration is not None:
        updates["verification_report_caveat"] = (
            f"The later report from round {best_iteration} was selected on an exact score tie."
        )
    else:
        updates["verification_report_caveat"] = None
    return {**state, **updates}


def verification_warnings_for(report) -> list[str]:
    """Return diagnostics for report fields that disagree in meaning."""
    if report is None:
        return []
    conflicts = getattr(report, "conflicts", []) or []
    claims = getattr(report, "claims", []) or []
    if conflicts and not any(getattr(claim, "status", None) == "contradicted" for claim in claims):
        return ["conflicts_without_contradicted_claims"]
    return []


def sufficiency_check(
    state: ResearchState,
    clock: Optional[Callable[[], float]] = None,
) -> ResearchState:
    """Pure-code Sufficiency Gate (Stage 7a) deciding CONTINUE or STOP.

    Stop order: sufficient, regression, specific retry/evidence/progress checks,
    iteration budget, then wall-clock budget.
    """
    t_start = time.perf_counter()
    raw_report = state.get("verification_report")
    if raw_report is None:
        raise ValueError(
            "ResearchState 'verification_report' is missing or None; cannot evaluate sufficiency."
        )

    report = _coerce_report(raw_report)
    sub_queries = state.get("sub_queries", []) or []
    clock_fn = clock if clock is not None else time.monotonic

    loop_started_at = state.get("loop_started_at")
    if loop_started_at is None:
        loop_started_at = float(clock_fn())

    iteration_count = int(state.get("iteration_count", 0) or 0)
    history = list(state.get("refinement_history", []) or [])
    current_hidden_dropped = dropped_contradicted_claims(history, through_iteration=iteration_count)
    triggers = extract_triggers(report, sub_queries, current_hidden_dropped)

    best_report = state.get("best_report")
    best_iteration = state.get("best_report_iteration")
    had_best_report = best_report is not None and best_iteration is not None
    candidate_score = score_report(report, iteration_count, sub_queries, history)
    if best_report is None or best_iteration is None:
        best_report = report
        best_iteration = iteration_count
        best_score = candidate_score
    else:
        best_score = score_report(best_report, best_iteration, sub_queries, history)
    candidate_is_worse = candidate_score > best_score
    is_better = candidate_score < best_score
    is_tie = (
        had_best_report
        and candidate_score == best_score
        and iteration_count > int(best_iteration or 0)
    )
    if is_better or is_tie:
        best_report = report
        best_iteration = iteration_count
        best_score = candidate_score

    scored_state = {
        **state,
        "best_report": best_report,
        "best_report_iteration": best_iteration,
        "best_report_llm_rating": (
            state.get("llm_reliability_rating") if is_better or is_tie
            else state.get("best_report_llm_rating")
        ),
        "best_report_tie_break_applied": (
            bool(is_tie) if is_better or is_tie
            else bool(state.get("best_report_tie_break_applied"))
        ),
        "loop_started_at": loop_started_at,
    }

    if not triggers:
        finalized = finalize_refinement_stop(scored_state, "sufficient")
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        logger.info(
            "sufficiency_check completed in %.2fms: STOP (sufficient, unresolved=%d).",
            elapsed_ms,
            len(finalized.get("unresolved_issues", []) or []),
        )
        return finalized

    current_fp = compute_trigger_fingerprint(triggers)
    existing_fps = list(state.get("trigger_fingerprints") or [])
    last_changed_count = state.get("last_changed_count")
    latest_record = history[-1] if history else None
    current_uncovered, current_contradicted = report_regression_components(
        report, sub_queries, history, through_iteration=iteration_count
    )
    open_issues_current = current_uncovered + current_contradicted
    before_uncovered = _record_value(latest_record, "uncovered_count_before", None)
    before_contradicted = _record_value(latest_record, "contradicted_count_before", None)
    if before_uncovered is None or before_contradicted is None:
        before_uncovered, before_contradicted = current_uncovered, current_contradicted
    open_issues_before = int(before_uncovered or 0) + int(before_contradicted or 0)

    stop_reason: Optional[str] = None
    if (
        iteration_count >= 1
        and candidate_is_worse
        and open_issues_current > open_issues_before
    ):
        stop_reason = "regressed"
    elif iteration_count >= 1 and report.overall_reliability == "unverified":
        stop_reason = "unverified_after_retry"
    elif iteration_count >= 1 and last_changed_count == 0:
        stop_reason = "no_new_evidence"
    elif iteration_count >= 1 and existing_fps and current_fp == existing_fps[-1]:
        # Note: Checked before appending current_fp; fires at iteration 1 even if MAX_ITERATIONS == 1.
        stop_reason = "no_progress"
    elif iteration_count >= refinement_config.MAX_ITERATIONS:
        stop_reason = "budget_exhausted"
    elif (float(clock_fn()) - float(loop_started_at)) >= refinement_config.REFINEMENT_TIME_BUDGET_S:
        stop_reason = "time_budget_exhausted"

    updated_fps = [*existing_fps, current_fp]
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    decision = f"STOP ({stop_reason})" if stop_reason else "CONTINUE"
    logger.info(
        "sufficiency_check completed in %.2fms: %s (iteration=%d, triggers=%d, unresolved=%d).",
        elapsed_ms,
        decision,
        iteration_count,
        len(triggers),
        0,
    )
    updated = {**scored_state, "trigger_fingerprints": updated_fps, "stop_reason": stop_reason}
    if stop_reason is not None:
        logger.info(
            "sufficiency_check stopping with uncovered+contradicted=%d before=%d "
            "(uncovered=%d, contradicted=%d)",
            open_issues_current,
            open_issues_before,
            current_uncovered,
            current_contradicted,
        )
        return finalize_refinement_stop(updated, stop_reason)
    return {**updated, "unresolved_issues": []}
