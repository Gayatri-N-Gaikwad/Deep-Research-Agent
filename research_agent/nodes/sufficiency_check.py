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


# Detail for a contradiction whose sub-query had no claims at all in the later report.
NOT_REVERIFIED_DETAIL = "contradiction not re-verified"


def normalize_sub_query(value: Any) -> str:
    """Normalize case and whitespace so sub-queries compare equal across rounds."""
    return " ".join(str(value or "").split()).casefold()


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


def _dropped_claim_to_issue(claim: dict[str, Any]) -> UnresolvedIssue:
    """Convert a contradicted claim snapshot that no later round re-verified."""
    return UnresolvedIssue(
        type="contradicted",
        sub_query=str(claim.get("sub_query", "")),
        target=str(claim.get("claim", "Previously contradicted claim")),
        detail=NOT_REVERIFIED_DETAIL,
        evidence_ids=list(claim.get("cited_ids", []) or []),
    )


def _is_valid_primary_single_source(claim: Claim) -> bool:
    """Primary attribution exempts only a single_source claim with a cited ID."""
    return (
        claim.status == "single_source"
        and claim.primary_item_id is not None
        and claim.primary_item_id in claim.supporting_ids
    )


def _single_source_share(report: VerificationReport) -> float:
    """Return the single_source share of claims, leaving out valid primary attributions."""
    eligible = [c for c in report.claims if not _is_valid_primary_single_source(c)]
    if not eligible:
        return 0.0
    return sum(1 for c in eligible if c.status == "single_source") / len(eligible)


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

    if _single_source_share(parsed) > refinement_config.SINGLE_SOURCE_THRESHOLD:
        for claim in parsed.claims:
            if claim.status == "single_source" and not _is_valid_primary_single_source(claim):
                triggers.append(_claim_to_issue(claim))

    triggers.extend(_dropped_claim_to_issue(claim) for claim in dropped_contradicted_claims)

    return triggers


def compute_trigger_fingerprint(triggers: Sequence[UnresolvedIssue]) -> str:
    """Compute a stable fingerprint from the set of (type, normalized sub-query) pairs.

    Ignores claim wording, notes, cited IDs, and how many claims share a sub-query,
    so LLM phrasing churn does not prevent no_progress detection.
    """
    tuples = sorted(
        {(trigger.type, normalize_sub_query(trigger.sub_query)) for trigger in triggers}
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

    issues.extend(_dropped_claim_to_issue(claim) for claim in dropped_contradicted_claims)

    return issues


def count_open_issues(
    report: VerificationReport | dict,
    original_sub_queries: Sequence[str] = (),
) -> int:
    """Count uncovered and contradicted sub-queries plus non-primary single-source claims."""
    parsed = _coerce_report(report)
    uncovered_count = len(_effective_uncovered_sub_queries(parsed, original_sub_queries))
    single_source_count = sum(
        1 for claim in parsed.claims
        if claim.status == "single_source" and not _is_valid_primary_single_source(claim)
    )
    return uncovered_count + len(_contradicted_sub_queries(parsed)) + single_source_count


def _snapshot_value(snapshot: Any, key: str, default: Any = None) -> Any:
    if isinstance(snapshot, dict):
        return snapshot.get(key, default)
    return getattr(snapshot, key, default)


def _record_value(record: Any, key: str, default: Any = None) -> Any:
    return _snapshot_value(record, key, default)


def dropped_contradicted_claims(
    history: Sequence[Any],
    through_iteration: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Return contradicted claims whose sub-query has no claims in the latest report.

    Matching is per sub-query, never by claim text or cited IDs: any later claim for
    the sub-query replaces its old contradiction (still open if that claim is itself
    contradicted, resolved otherwise). With no later claim, nothing re-verified it.
    """
    records = sorted(
        (
            record for record in history
            if through_iteration is None
            or int(_record_value(record, "iteration", 0) or 0) <= through_iteration
        ),
        key=lambda record: int(_record_value(record, "iteration", 0) or 0),
    )
    if not records:
        return []

    rounds = [_record_value(records[0], "claims_before", [])]
    rounds.extend(_record_value(record, "claims_after", []) for record in records)

    open_claims: dict[str, list[dict[str, Any]]] = {}
    latest: dict[str, list[dict[str, Any]]] = {}
    for claims in rounds:
        latest = {}
        for claim in claims or []:
            latest.setdefault(normalize_sub_query(claim.get("sub_query")), []).append(claim)
        for sub_query, sub_query_claims in latest.items():
            open_claims[sub_query] = [
                claim for claim in sub_query_claims if claim.get("status") == "contradicted"
            ]

    return [
        claim
        for sub_query, claims in open_claims.items()
        if sub_query not in latest
        for claim in claims
    ]


def _contradicted_sub_queries(
    report: VerificationReport,
    dropped: Sequence[dict[str, Any]] = (),
) -> set[str]:
    """Return the distinct sub-queries with an open contradiction, current or carried."""
    return {
        normalize_sub_query(claim.sub_query)
        for claim in report.claims
        if claim.status == "contradicted"
    } | {normalize_sub_query(claim.get("sub_query")) for claim in dropped}


def report_regression_components(
    report: VerificationReport | dict,
    original_sub_queries: Sequence[str],
    history: Sequence[Any] = (),
    through_iteration: Optional[int] = None,
) -> tuple[int, int]:
    """Return (uncovered, contradicted) sub-query counts, including carried contradictions."""
    parsed = _coerce_report(report)
    dropped = dropped_contradicted_claims(history, through_iteration=through_iteration)
    return (
        len(_effective_uncovered_sub_queries(parsed, original_sub_queries)),
        len(_contradicted_sub_queries(parsed, dropped)),
    )


def score_report(
    report: VerificationReport | dict,
    original_sub_queries: Sequence[str] = (),
) -> tuple[int, float, int]:
    """Return the lower-is-better key (uncovered count, single_source share, -consistent count).

    Contradictions are deliberately absent: finding a conflict is not a worse report.
    """
    parsed = _coerce_report(report)
    return (
        len(_effective_uncovered_sub_queries(parsed, original_sub_queries)),
        _single_source_share(parsed),
        -sum(1 for claim in parsed.claims if claim.status == "consistent"),
    )


def count_open_issues_with_history(
    report: VerificationReport | dict,
    original_sub_queries: Sequence[str],
    history: Sequence[Any],
    through_iteration: Optional[int] = None,
) -> int:
    parsed = _coerce_report(report)
    dropped = dropped_contradicted_claims(history, through_iteration)
    carried = _contradicted_sub_queries(parsed, dropped) - _contradicted_sub_queries(parsed)
    return count_open_issues(parsed, original_sub_queries) + len(carried)


def latest_report_round(history: Sequence[Any]) -> int:
    """Return the round that produced the latest report (0 = first pass).

    iteration_count is not used: it also advances on no_new_evidence, which produces
    no report. Records with a stop_reason are rounds that ended without one.
    """
    rounds = [
        int(_record_value(record, "iteration", 0) or 0)
        for record in history
        if _record_value(record, "stop_reason") is None
    ]
    return max(rounds, default=0)


def _carried_conflicts(
    discarded_report: VerificationReport,
    history: Sequence[Any],
    restored_issues: Sequence[UnresolvedIssue],
) -> list[UnresolvedIssue]:
    """Return contradictions from discarded rounds, skipping any the restored report already lists."""
    note = f"from round {latest_report_round(history)}, not in the restored report"
    conflicts = [
        _claim_to_issue(claim).model_copy(update={"detail": note})
        for claim in discarded_report.claims
        if claim.status == "contradicted"
    ]
    conflicts.extend(_dropped_claim_to_issue(c) for c in dropped_contradicted_claims(history))

    def identity(issue: UnresolvedIssue) -> tuple[str, str]:
        return normalize_sub_query(issue.sub_query), normalize_sub_query(issue.target)

    listed = {identity(issue) for issue in restored_issues if issue.type == "contradicted"}
    return [issue for issue in conflicts if identity(issue) not in listed]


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
    updates: dict[str, Any] = {
        "stop_reason": stop_reason,
        "discarded_verification_report": None,
        "carried_conflicts": [],
    }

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
            if current_report is not None and current_report != report:
                carried = _carried_conflicts(
                    _coerce_report(current_report), history, updates["unresolved_issues"]
                )
                updates["discarded_verification_report"] = current_report
                updates["carried_conflicts"] = carried
                updates["unresolved_issues"] = [*updates["unresolved_issues"], *carried]
            updates["verification_warnings"] = verification_warnings_for(report)
            uncovered, single_source_share, negative_consistent = score_report(report, sub_queries)
            caveat = (
                f"Best verification report from round {iteration} restored after stop: {stop_reason}. "
                f"Its score components were uncovered={uncovered}, "
                f"single_source_share={single_source_share:.2f}, "
                f"consistent={-negative_consistent}."
            )
            if state.get("best_report_tie_break_applied"):
                caveat += " The later round was selected on an exact score tie."
            if stop_reason == "regressed" and history:
                last = history[-1]
                caveat += (
                    " Regression check: uncovered sub-queries rose from "
                    f"{int(_record_value(last, 'uncovered_count_before', 0) or 0)} to "
                    f"{int(_record_value(last, 'uncovered_count_after', 0) or 0)}."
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
    candidate_score = score_report(report, sub_queries)
    if best_report is None or best_iteration is None:
        best_report = report
        best_iteration = iteration_count
        best_score = candidate_score
    else:
        best_score = score_report(best_report, sub_queries)
    candidate_is_worse = candidate_score > best_score
    is_better = candidate_score < best_score
    is_tie = (
        had_best_report
        and candidate_score == best_score
        and iteration_count > int(best_iteration or 0)
    )
    # A sufficient report is the final report, whatever its score.
    if is_better or is_tie or not triggers:
        best_report = report
        best_iteration = iteration_count
        best_score = candidate_score

    scored_state = {
        **state,
        "best_report": best_report,
        "best_report_iteration": best_iteration,
        "best_report_llm_rating": (
            state.get("llm_reliability_rating") if is_better or is_tie or not triggers
            else state.get("best_report_llm_rating")
        ),
        "best_report_tie_break_applied": (
            bool(is_tie) if is_better or is_tie or not triggers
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
    before_uncovered = _record_value(latest_record, "uncovered_count_before", None)
    if before_uncovered is None:
        before_uncovered = current_uncovered

    stop_reason: Optional[str] = None
    if (
        iteration_count >= 1
        and candidate_is_worse
        and current_uncovered > int(before_uncovered)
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
            "sufficiency_check stopping with uncovered=%d (before=%d), contradicted=%d",
            current_uncovered,
            int(before_uncovered),
            current_contradicted,
        )
        return finalize_refinement_stop(updated, stop_reason)
    return {**updated, "unresolved_issues": []}
