"""Stage 7a Sufficiency Gate node and pure helper functions (no LLM)."""

import logging
import re
import time
from typing import Any, Callable, Optional, Sequence

from research_agent import refinement_config
from research_agent.comparability import metrics_in
from research_agent.data_basis import claim_years, is_past_forecast
from research_agent.evidence_models import Claim, EvidenceItem, VerificationReport
from research_agent.explanation_quotes import gives_reason
from research_agent.figures import Figure, figures_in, missing_figures, same_figure
from research_agent.nodes.cross_verification import (
    _RELIABILITY_RANK,
    _apply_reliability_cap,
    _claim_warnings,
    FIRST_ATTEMPT_WARNING,
)
from research_agent.query_requirements import (
    has_forecast_gap,
    query_requirements,
    requirement_issues,
)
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
    """Convert an open contradiction found by dropped_contradicted_claims."""
    return UnresolvedIssue(
        type="contradicted",
        sub_query=str(claim.get("sub_query", "")),
        target=str(claim.get("claim", "Previously contradicted claim")),
        detail=str(claim.get("detail") or NOT_REVERIFIED_DETAIL),
        evidence_ids=list(claim.get("cited_ids", []) or []),
    )


def _claim_identity(sub_query: Any, claim: Any) -> tuple[str, str]:
    return normalize_sub_query(sub_query), normalize_sub_query(claim)


def _carried_claims(
    report: VerificationReport,
    dropped: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return the open contradictions that the report does not already list."""
    listed = {
        _claim_identity(claim.sub_query, claim.claim)
        for claim in report.claims
        if claim.status == "contradicted"
    }
    return [c for c in dropped if _claim_identity(c.get("sub_query"), c.get("claim")) not in listed]


def _contradiction_issues(
    report: VerificationReport,
    dropped: Sequence[dict[str, Any]],
) -> list[UnresolvedIssue]:
    """List every open contradiction once: the report's own claims, then the carried ones."""
    not_reverified = {
        _claim_identity(c.get("sub_query"), c.get("claim"))
        for c in dropped
        if c.get("detail") == NOT_REVERIFIED_DETAIL
    }
    issues = []
    for claim in report.claims:
        if claim.status == "contradicted":
            issue = _claim_to_issue(claim)
            if _claim_identity(claim.sub_query, claim.claim) in not_reverified:
                issue = issue.model_copy(update={"detail": NOT_REVERIFIED_DETAIL})
            issues.append(issue)
    return [*issues, *(_dropped_claim_to_issue(c) for c in _carried_claims(report, dropped))]


def _single_source_share(report: VerificationReport) -> float:
    """Return the single_source share, leaving out valid primary attributions and past forecasts."""
    eligible = [c for c in report.claims if not c.is_primary_single_source and not is_past_forecast(c)]
    if not eligible:
        return 0.0
    return sum(1 for c in eligible if c.status == "single_source") / len(eligible)


def extract_triggers(
    report: VerificationReport | dict,
    original_sub_queries: Sequence[str],
    dropped_contradicted_claims: Sequence[dict[str, Any]] = (),
    raw_query: str = "",
) -> list[UnresolvedIssue]:
    """Extract looping triggers: uncovered, contradicted, open requirements, single_source.

    - uncovered: every sub-query in uncovered_sub_queries (plus all original_sub_queries
      when there are zero claims and reliability is 'low' or 'unverified').
    - contradicted: every open contradiction, in the report or carried from another round.
    - open requirements of raw_query (see requirement_issues); all of them block "sufficient".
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

    triggers.extend(_contradiction_issues(parsed, dropped_contradicted_claims))
    triggers.extend(requirement_issues(parsed, raw_query, original_sub_queries, blocking_only=True))

    if _single_source_share(parsed) > refinement_config.SINGLE_SOURCE_THRESHOLD:
        for claim in parsed.claims:
            if (
                claim.status == "single_source"
                and not claim.is_primary_single_source
                and not is_past_forecast(claim)
            ):
                triggers.append(_claim_to_issue(claim))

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
    raw_query: str = "",
) -> list[UnresolvedIssue]:
    """Return all open issues in the report regardless of the loop threshold.

    Includes uncovered sub-queries, contradicted claims, open requirements of raw_query, and
    non-primary single_source claims so Stage 8 Synthesis can hedge or flag gaps on stop.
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

    issues.extend(_contradiction_issues(parsed, dropped_contradicted_claims))
    issues.extend(requirement_issues(parsed, raw_query, original_sub_queries))

    for claim in parsed.claims:
        if claim.status == "single_source" and not claim.is_primary_single_source:
            issues.append(_claim_to_issue(claim))

    return issues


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
    """Return the contradictions still open after the recorded rounds.

    Matching is per sub-query, never by claim text or cited IDs: a sub-query's open
    contradictions are those of the last round that made any claim about it, so a later
    round that re-verifies it without a contradiction resolves the old one. Each returned
    snapshot also has the "round" that found it and a "detail" label.
    """
    records = sorted(
        (
            record for record in history
            # A record with a stop_reason is a round that ended without a report.
            if _record_value(record, "stop_reason") is None
            and (
                through_iteration is None
                or int(_record_value(record, "iteration", 0) or 0) <= through_iteration
            )
        ),
        key=lambda record: int(_record_value(record, "iteration", 0) or 0),
    )
    if not records:
        return []

    rounds = [(0, _record_value(records[0], "claims_before", []))]
    rounds.extend(
        (int(_record_value(record, "iteration", 0) or 0), _record_value(record, "claims_after", []))
        for record in records
    )
    latest_round = rounds[-1][0]

    open_claims: dict[str, list[dict[str, Any]]] = {}
    for round_number, claims in rounds:
        detail = (
            f"from round {round_number}, not in the final report"
            if round_number == latest_round
            else NOT_REVERIFIED_DETAIL
        )
        for sub_query in {normalize_sub_query(c.get("sub_query")) for c in claims or []}:
            open_claims[sub_query] = [
                {**claim, "round": round_number, "detail": detail}
                for claim in claims
                if claim.get("status") == "contradicted"
                and normalize_sub_query(claim.get("sub_query")) == sub_query
            ]
    return [claim for claims in open_claims.values() for claim in claims]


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


def _sub_query_rank(claims: Sequence[Claim], raw_query: str = "") -> int:
    """Rank a sub-query by its best claim, so the number of claims does not matter.

    A forecast for a past year ranks lowest, unless the user asked for a forecast.
    """
    forecasts_wanted = query_requirements(raw_query).asks_forecast

    def rank(claim: Claim) -> int:
        if is_past_forecast(claim) and not forecasts_wanted:
            return 1
        if claim.is_primary_single_source:
            return 3
        return {"consistent": 4, "single_source": 2, "contradicted": 1}[claim.status]

    return max(map(rank, claims), default=0)


def _claims_for(report: VerificationReport, sub_query: str) -> list[Claim]:
    key = normalize_sub_query(sub_query)
    return [claim for claim in report.claims if normalize_sub_query(claim.sub_query) == key]


def score_report(
    report: VerificationReport | dict,
    original_sub_queries: Sequence[str] = (),
    raw_query: str = "",
) -> tuple[int, int]:
    """Return the lower-is-better key (uncovered count, -sum of sub-query ranks)."""
    parsed = _coerce_report(report)
    ranks = [
        _sub_query_rank(_claims_for(parsed, sq), raw_query) for sq in dict.fromkeys(original_sub_queries)
    ]
    return ranks.count(0), -sum(ranks)


def progress_key(
    report: VerificationReport,
    sub_queries: Sequence[str],
    raw_query: str,
) -> tuple[int, int, int]:
    """Return the lower-is-better key (uncovered, open blocking requirements, -sum of ranks)."""
    uncovered, negative_rank_sum = score_report(report, sub_queries, raw_query)
    requirements = requirement_issues(report, raw_query, sub_queries, blocking_only=True)
    return uncovered, len(requirements), negative_rank_sum


def _claim_gap_count(claims: Sequence[Claim], raw_query: str) -> int:
    """Count the blocking gaps that a sub-query's own claims bring into the report."""
    if not claims:
        return 0
    report = VerificationReport(claims=list(claims), overall_reliability="low", summary="")
    issues = requirement_issues(report, raw_query, [claims[0].sub_query], blocking_only=True)
    return sum(issue.type in ("misattributed_source", "forecast_only") for issue in issues)


def _claims_worth_adding(
    claims: Sequence[Claim],
    reports_by_round: dict[int, VerificationReport],
    source_rounds: dict[str, int],
    raw_query: str,
) -> list[tuple[int, Claim]]:
    """Find claims in unused reports that meet an open requirement or show the past forecast.

    A reason without verified quotes is never added.
    """
    chosen = {normalize_sub_query(sq): n for sq, n in source_rounds.items()}
    kept = list(claims)
    added: list[tuple[int, Claim]] = []

    def open_count(candidates: Sequence[Claim]) -> int:
        report = VerificationReport(claims=list(candidates), overall_reliability="low", summary="")
        return len(requirement_issues(report, raw_query, list(source_rounds), blocking_only=True))

    for n in sorted(reports_by_round, reverse=True):
        for claim in reports_by_round[n].claims:
            sub_query = normalize_sub_query(claim.sub_query)
            if claim.status == "contradicted" or chosen.get(sub_query, n) == n:
                continue
            if gives_reason(claim, raw_query) and not claim.quotes:
                continue
            is_first_forecast = is_past_forecast(claim) and not any(
                is_past_forecast(other) and normalize_sub_query(other.sub_query) == sub_query for other in kept
            )
            before, after = open_count(kept), open_count([*kept, claim])
            if after < before or (is_first_forecast and after == before):
                kept.append(claim)
                added.append((n, claim))
    return added


def _all_in(figures: Sequence[Figure], others: Sequence[Figure]) -> bool:
    return all(any(same_figure(figure, other) for other in others) for figure in figures)


def _is_fuller(earlier: Claim, later: Claim, items: dict[str, EvidenceItem]) -> bool:
    """Return True when ``earlier`` says the same as ``later``, with more figures, and still holds.

    Same means the same cited sources, status, basis, metric, year and main (first) figure.
    """
    mine, theirs = figures_in(earlier.claim), figures_in(later.claim)
    cited = set(earlier.supporting_ids)
    metrics, years = metrics_in(earlier.claim), claim_years(earlier)
    return (
        earlier.status == later.status != "contradicted"
        and not earlier.contradicting_ids
        and earlier.data_basis == later.data_basis
        and cited == set(later.supporting_ids) and cited <= items.keys()
        and bool(metrics) and metrics == metrics_in(later.claim)
        and bool(years) and years == claim_years(later)
        and bool(mine and theirs) and same_figure(mine[0], theirs[0])
        and _all_in(theirs, mine) and not _all_in(mine, theirs)
        # The checks made now: figures in the cited pages, attribution, and support warnings.
        and not missing_figures(earlier.claim, "\n".join(f"{items[e].title}\n{items[e].content}" for e in cited))
        and "misattributed" not in earlier.organization_support.values()
        and len(_claim_warnings(earlier, items)) <= len(_claim_warnings(later, items))
    )


def _with_fuller_claims(
    claims: Sequence[Claim],
    earlier_rounds: dict[int, list[Claim]],
    items: dict[str, EvidenceItem],
) -> tuple[list[Claim], list[str]]:
    """Replace claims that an earlier round gave with more figures; return them with warnings."""
    result, warnings = list(claims), []
    for index, claim in enumerate(claims):
        stated = [figure for kept in result for figure in figures_in(kept.claim)]
        for n in sorted(earlier_rounds, reverse=True):
            fuller = next((
                earlier for earlier in earlier_rounds[n]
                if _is_fuller(earlier, claim, items) and not _all_in(figures_in(earlier.claim), stated)
            ), None)
            if fuller is not None:
                result[index] = fuller
                warnings.append(f"fuller claim kept from round {n}: {fuller.claim}")
                break
    return result, warnings


def merge_reports(
    reports_by_round: dict[int, VerificationReport],
    sub_queries: Sequence[str],
    dropped: Sequence[dict[str, Any]] = (),
    llm_ratings: Optional[dict[int, Optional[str]]] = None,
    raw_query: str = "",
    evidence_store: Sequence[EvidenceItem] = (),
) -> tuple[VerificationReport, dict[str, int]]:
    """Assemble the best report per sub-query; return it with each sub-query's source round.

    Every sub-query takes its claims from the round with the fewest misattributed or
    forecast-only claims for it, then the best rank, ties going to the later round. Ranks only choose the round: each claim keeps its own status, and
    an open contradiction from another round adds a warning to the claims it disputes.
    A claim from another round is added, with a warning, when it meets a requirement of
    raw_query that is otherwise open, or when it is the only forecast shown for a past year.
    A claim that repeats an earlier one with fewer figures is replaced by the earlier one.
    """
    items_by_id = {item.id: item for item in evidence_store}
    source_rounds: dict[str, int] = {}
    claims: list[Claim] = []
    merge_warnings: list[str] = []
    for sub_query in dict.fromkeys(sub_queries):
        by_round = {n: _claims_for(report, sub_query) for n, report in reports_by_round.items()}
        clean_rounds = [
            n for n in sorted(by_round)
            if by_round[n] and all(c.status != "contradicted" for c in by_round[n])
        ]
        # Claims a round would contribute: a later clean round resolves its contradictions.
        usable = {
            n: [
                claim for claim in round_claims
                if claim.status != "contradicted" or not any(later > n for later in clean_rounds)
            ]
            for n, round_claims in by_round.items()
        }
        best = max(usable, key=lambda n: (
            bool(usable[n]), -_claim_gap_count(usable[n], raw_query), _sub_query_rank(usable[n], raw_query), n,
        ))
        if not usable[best]:
            continue
        source_rounds[sub_query] = best
        resolved_in = next((n for n in clean_rounds if n > best), None)
        disputed_in = sorted({
            claim["round"] for claim in dropped
            if claim["round"] > best
            and normalize_sub_query(claim.get("sub_query")) == normalize_sub_query(sub_query)
        })
        round_claims = by_round[best]
        if not disputed_in:
            last_dispute = max((n for n in by_round if any(c.status == "contradicted" for c in by_round[n])), default=-1)
            earlier_rounds = {n: by_round[n] for n in by_round if last_dispute < n < best}
            round_claims, fuller_warnings = _with_fuller_claims(round_claims, earlier_rounds, items_by_id)
            merge_warnings.extend(fuller_warnings)
        for claim in round_claims:
            if claim.status == "contradicted" and resolved_in is not None:
                merge_warnings.append(
                    f"contradiction from round {best} was not found again in round {resolved_in}: {claim.claim}"
                )
                continue
            claims.append(claim)
            if claim.status != "contradicted":
                merge_warnings.extend(
                    f"contradicted by round {n} evidence: {claim.claim}" for n in disputed_in
                )

    added = _claims_worth_adding(claims, reports_by_round, source_rounds, raw_query)
    claims.extend(claim for _, claim in added)
    merge_warnings.extend(f"claim added from round {n}: {claim.claim}" for n, claim in added)

    used = sorted({*source_rounds.values(), *(n for n, _ in added)})
    if not used:
        return reports_by_round[max(reports_by_round)], {}
    if len(used) == 1 and not merge_warnings:
        return reports_by_round[used[0]], source_rounds

    used_reports = [reports_by_round[n] for n in used]
    warnings = list(dict.fromkeys(
        [*(w for report in used_reports for w in report.warnings), *merge_warnings]
    ))
    uncovered = [sq for sq in dict.fromkeys(sub_queries) if sq not in source_rounds]
    if _carried_claims(VerificationReport(
        claims=claims, conflicts=[], uncovered_sub_queries=[], overall_reliability="low", summary="",
    ), dropped):
        reliability = "low"
    else:
        reliability = _apply_reliability_cap(
            _lowest_rating(used, reports_by_round, llm_ratings or {}),
            claims,
            uncovered,
            retry_unusable=any(w.startswith(FIRST_ATTEMPT_WARNING) for w in warnings),
            forecast_only=has_forecast_gap(claims, raw_query),
        )
    return VerificationReport(
        claims=claims,
        conflicts=list(dict.fromkeys(c for report in used_reports for c in report.conflicts)),
        uncovered_sub_queries=uncovered,
        overall_reliability=reliability,
        summary=" ".join(f"Round {n}: {reports_by_round[n].summary}" for n in used),
        warnings=warnings,
    ), source_rounds


def _lowest_rating(
    rounds: Sequence[int],
    reports_by_round: dict[int, VerificationReport],
    llm_ratings: dict[int, Optional[str]],
) -> str:
    """Return the lowest raw LLM rating of the rounds; a round without one counts its final rating."""
    ratings = [llm_ratings.get(n) or reports_by_round[n].overall_reliability for n in rounds]
    return min(ratings, key=_RELIABILITY_RANK.__getitem__)


def count_open_issues_with_history(
    report: VerificationReport | dict,
    original_sub_queries: Sequence[str],
    history: Sequence[Any],
    through_iteration: Optional[int] = None,
    raw_query: str = "",
) -> int:
    """Count the issues that build_unresolved_issues lists, so both numbers always agree."""
    dropped = dropped_contradicted_claims(history, through_iteration)
    return len(build_unresolved_issues(report, original_sub_queries, dropped, raw_query))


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


def finalize_refinement_stop(
    state: ResearchState,
    stop_reason: str,
) -> ResearchState:
    """Apply the shared unresolved-issue policy for every Stage 7 stop.

    verification_report is already the merged report: the gate merges after every round.
    """
    updates: dict[str, Any] = {"stop_reason": stop_reason, "verification_report_caveat": None}
    report = state.get("verification_report")
    if report is not None:
        parsed = _coerce_report(report)
        sub_queries = state.get("sub_queries", []) or []
        dropped = dropped_contradicted_claims(state.get("refinement_history", []) or [])
        updates["unresolved_issues"] = build_unresolved_issues(
            parsed, sub_queries, dropped_contradicted_claims=dropped, raw_query=state.get("raw_query", "") or ""
        )
        updates["carried_conflicts"] = [
            _dropped_claim_to_issue(claim) for claim in _carried_claims(parsed, dropped)
        ]
        updates["verification_warnings"] = verification_warnings_for(parsed)
        updates["verification_report_caveat"] = _merge_caveat(state)
    return {**state, **updates}


def _merge_caveat(state: ResearchState) -> Optional[str]:
    """Explain a final report that is not simply the latest round's report."""
    used = sorted(set((state.get("report_source_rounds") or {}).values()))
    if len(used) > 1:
        return f"Final report combines claims from rounds {', '.join(map(str, used))}."
    if used and state.get("discarded_verification_report") is not None:
        return f"Final report uses claims from round {used[0]}, not the latest round."
    return None


def verification_warnings_for(report) -> list[str]:
    """Return the verifier's own warnings plus diagnostics for fields that disagree in meaning."""
    if report is None:
        return []
    warnings = list(getattr(report, "warnings", []) or [])
    conflicts = getattr(report, "conflicts", []) or []
    claims = getattr(report, "claims", []) or []
    if conflicts and not any(getattr(claim, "status", None) == "contradicted" for claim in claims):
        warnings.append("conflicts_without_contradicted_claims")
    return warnings


def sufficiency_check(
    state: ResearchState,
    clock: Optional[Callable[[], float]] = None,
) -> ResearchState:
    """Pure-code Sufficiency Gate (Stage 7a) deciding CONTINUE or STOP.

    Merges the latest round's report into the best report per sub-query first, and judges
    the merged report. Stop order: empty plan, sufficient, specific retry/evidence/progress
    checks, iteration budget, then wall-clock budget.
    """
    t_start = time.perf_counter()
    raw_report = state.get("verification_report")
    if raw_report is None:
        raise ValueError(
            "ResearchState 'verification_report' is missing or None; cannot evaluate sufficiency."
        )

    latest_report = _coerce_report(raw_report)
    sub_queries = state.get("sub_queries", []) or []
    clock_fn = clock if clock is not None else time.monotonic

    loop_started_at = state.get("loop_started_at")
    if loop_started_at is None:
        loop_started_at = float(clock_fn())

    if not any(str(sub_query or "").strip() for sub_query in sub_queries):
        # Without sub-queries nothing was researched, so "no triggers" must not mean sufficient.
        logger.error("sufficiency_check: STOP (empty_plan) - state has no sub-queries.")
        return finalize_refinement_stop({**state, "loop_started_at": loop_started_at}, "empty_plan")

    iteration_count = int(state.get("iteration_count", 0) or 0)
    history = list(state.get("refinement_history", []) or [])
    dropped = dropped_contradicted_claims(history, through_iteration=iteration_count)
    earlier_reports = {
        n: report for n, report in (state.get("reports_by_round") or {}).items() if n < iteration_count
    }
    reports_by_round = {**earlier_reports, iteration_count: latest_report}
    ratings_by_round = {
        **(state.get("llm_ratings_by_round") or {}),
        iteration_count: state.get("llm_reliability_rating"),
    }
    raw_query = state.get("raw_query", "") or ""
    report, source_rounds = merge_reports(
        reports_by_round, sub_queries, dropped, ratings_by_round, raw_query=raw_query,
        evidence_store=state.get("evidence_store") or [],
    )
    triggers = extract_triggers(report, sub_queries, dropped, raw_query)
    unresolved_count = len(build_unresolved_issues(report, sub_queries, dropped, raw_query))

    score = progress_key(report, sub_queries, raw_query)
    improved = True
    if earlier_reports:
        earlier, _ = merge_reports(earlier_reports, sub_queries, raw_query=raw_query)
        before = progress_key(earlier, sub_queries, raw_query)
        improved = score < before
        logger.info(
            "sufficiency_check progress: uncovered %d->%d, open_requirements %d->%d, rank_sum %d->%d, improved=%s",
            before[0], score[0], before[1], score[1], -before[2], -score[2], improved,
        )

    used_rounds = sorted(set(source_rounds.values()))
    source_by_key = {normalize_sub_query(sq): n for sq, n in source_rounds.items()}
    latest_fully_used = not used_rounds or (
        iteration_count in used_rounds
        and all(
            source_by_key.get(normalize_sub_query(claim.sub_query), iteration_count) == iteration_count
            for claim in latest_report.claims
        )
    )
    scored_state = {
        **state,
        "verification_report": report,
        "reports_by_round": reports_by_round,
        "report_source_rounds": source_rounds,
        "discarded_verification_report": None if latest_fully_used else latest_report,
        "carried_conflicts": [
            _dropped_claim_to_issue(claim) for claim in _carried_claims(report, dropped)
        ],
        "verification_warnings": verification_warnings_for(report),
        "llm_ratings_by_round": ratings_by_round,
        "llm_reliability_rating": (
            min(
                (r for r in map(ratings_by_round.get, used_rounds) if r),
                key=_RELIABILITY_RANK.__getitem__,
                default=None,
            )
            if used_rounds
            else ratings_by_round[iteration_count]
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

    stop_reason: Optional[str] = None
    if iteration_count >= 1 and latest_report.overall_reliability == "unverified":
        stop_reason = "unverified_after_retry"
    elif iteration_count >= 1 and last_changed_count == 0:
        stop_reason = "no_new_evidence"
    elif iteration_count >= 1 and not improved:
        # Checked before the iteration budget, so it also fires when MAX_ITERATIONS == 1.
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
        unresolved_count,
    )
    updated = {**scored_state, "trigger_fingerprints": updated_fps, "stop_reason": stop_reason}
    if stop_reason is not None:
        logger.info(
            "sufficiency_check stopping with uncovered=%d, open_requirements=%d, rank_sum=%d, source_rounds=%s",
            score[0], score[1], -score[2], source_rounds,
        )
        return finalize_refinement_stop(updated, stop_reason)
    return {**updated, "unresolved_issues": []}
