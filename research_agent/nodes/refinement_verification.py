"""Stage 7c Refinement Verification node and selection wrapper."""

import logging
import time
from typing import Optional, Sequence

from research_agent import refinement_config
from research_agent.evidence_models import EvidenceItem, VerificationReport
from research_agent.nodes.cross_verification import cross_verification
from research_agent.nodes.evidence_store import select_for_verification
from research_agent.nodes.refinement_search import count_claim_statuses
from research_agent.nodes.sufficiency_check import (
    count_open_issues_with_history,
    finalize_refinement_stop,
    report_regression_components,
    verification_warnings_for,
)
from research_agent.nodes.refinement_search import snapshot_claims
from research_agent.organization_config import organization_owns_domain, organizations_named_in
from research_agent.refinement_models import RefinementRecord
from research_agent.state import ResearchState

logger = logging.getLogger(__name__)


def select_for_reverification(
    store: Sequence[EvidenceItem],
    original_sub_queries: Sequence[str],
    previous_report: Optional[VerificationReport],
    last_new_evidence_ids: dict[str, list[str]],
    per_sub_query: int = 3,
    base_max_items: Optional[int] = None,
    new_per_query: Optional[int] = None,
    hard_max: Optional[int] = None,
) -> list[EvidenceItem]:
    """Select evidence for re-verification, retaining the original list return contract."""
    items, _diagnostics = select_for_reverification_with_diagnostics(
        store=store,
        original_sub_queries=original_sub_queries,
        previous_report=previous_report,
        last_new_evidence_ids=last_new_evidence_ids,
        per_sub_query=per_sub_query,
        base_max_items=base_max_items,
        new_per_query=new_per_query,
        hard_max=hard_max,
    )
    return items


def _organization_pin_ids(store: Sequence[EvidenceItem], text: str) -> set[str]:
    """Return the best-ranked items on the domains of organizations named in text."""
    ordered = sorted(store, key=lambda item: (item.batch_index, item.rank))
    pinned: set[str] = set()
    for organization in organizations_named_in(text):
        owned = [item.id for item in ordered if organization_owns_domain(organization, item.domain)]
        pinned.update(owned[: refinement_config.REVERIFY_PER_ORGANIZATION])
    return pinned


def select_for_reverification_with_diagnostics(
    store: Sequence[EvidenceItem],
    original_sub_queries: Sequence[str],
    previous_report: Optional[VerificationReport],
    last_new_evidence_ids: dict[str, list[str]],
    per_sub_query: int = 3,
    base_max_items: Optional[int] = None,
    new_per_query: Optional[int] = None,
    hard_max: Optional[int] = None,
    raw_query: str = "",
) -> tuple[list[EvidenceItem], dict[str, list[str]]]:
    """Select re-verification evidence and report the final forced-pin IDs.

    Starts from select_for_verification, then force-includes:
      1. Stability pin: IDs cited by prior contradicted and single_source claims.
      2. New-evidence pin: top REVERIFY_NEW_PER_QUERY IDs per refinement query.
      3. Organization pin: top REVERIFY_PER_ORGANIZATION IDs from the explicit domains of
         each organization named in the raw query or sub-queries.

    Expands the cap by forced items up to REVERIFY_HARD_MAX. When REVERIFY_HARD_MAX
    is exceeded, drops lowest-ordered non-forced items first, then organization-only,
    then pinned-old-only items, and pinned-new items last. Returns items ordered by
    (batch_index, rank) ascending.
    """
    eff_base_max = (
        refinement_config.REVERIFY_BASE_MAX_ITEMS
        if base_max_items is None
        else base_max_items
    )
    eff_new_per_query = (
        refinement_config.REVERIFY_NEW_PER_QUERY
        if new_per_query is None
        else new_per_query
    )
    eff_hard_max = (
        refinement_config.REVERIFY_HARD_MAX
        if hard_max is None
        else hard_max
    )

    store_by_id = {item.id: item for item in store}
    base_selected, _ = select_for_verification(
        store,
        original_sub_queries,
        per_sub_query=per_sub_query,
        max_items=eff_base_max,
    )

    pinned_old_ids: set[str] = set()
    if previous_report is not None:
        for claim in previous_report.claims:
            if claim.status in ("contradicted", "single_source"):
                for eid in (*claim.supporting_ids, *claim.contradicting_ids):
                    if eid in store_by_id:
                        pinned_old_ids.add(eid)

    pinned_new_ids: set[str] = set()
    for eid_list in last_new_evidence_ids.values():
        resolved = [store_by_id[eid] for eid in eid_list if eid in store_by_id]
        resolved.sort(key=lambda item: (item.batch_index, item.rank))
        for item in resolved[:eff_new_per_query]:
            pinned_new_ids.add(item.id)

    pinned_org_ids = _organization_pin_ids(store, "\n".join([raw_query, *original_sub_queries]))

    combined_ids: set[str] = (
        {item.id for item in base_selected} | pinned_old_ids | pinned_new_ids | pinned_org_ids
    )
    combined_ordered = sorted(
        (store_by_id[eid] for eid in combined_ids),
        key=lambda item: (item.batch_index, item.rank),
    )

    if len(combined_ordered) <= eff_hard_max:
        selected = combined_ordered
    else:
        # Trim excess from lowest-ordered (highest batch_index, rank):
        # non-forced first, then organization-only, pinned-old-only, and pinned-new last.
        non_forced = [
            item
            for item in reversed(combined_ordered)
            if item.id not in pinned_old_ids | pinned_new_ids | pinned_org_ids
        ]
        pinned_org_only = [
            item
            for item in reversed(combined_ordered)
            if item.id in pinned_org_ids and item.id not in pinned_old_ids | pinned_new_ids
        ]
        pinned_old_only = [
            item
            for item in reversed(combined_ordered)
            if item.id in pinned_old_ids and item.id not in pinned_new_ids
        ]
        pinned_new_ordered = [
            item
            for item in reversed(combined_ordered)
            if item.id in pinned_new_ids
        ]

        drop_order = [*non_forced, *pinned_org_only, *pinned_old_only, *pinned_new_ordered]
        excess = len(combined_ordered) - eff_hard_max
        dropped_ids = {item.id for item in drop_order[:excess]}
        selected = [item for item in combined_ordered if item.id not in dropped_ids]

    diagnostics = {
        "shown_to_verifier_ids": [item.id for item in selected],
        "stability_pinned_ids": [item.id for item in selected if item.id in pinned_old_ids],
        "new_evidence_pinned_ids": [item.id for item in selected if item.id in pinned_new_ids],
        "organization_pinned_ids": [item.id for item in selected if item.id in pinned_org_ids],
    }
    return selected, diagnostics


def _collect_round_evidence_stats(
    store: Sequence[EvidenceItem],
    last_new_evidence_ids: dict[str, list[str]],
    current_batch_index: int,
) -> tuple[list[str], int, int]:
    """Compute ordered changed IDs, items_added, and items_retagged for RefinementRecord."""
    unique_ids = {
        eid
        for eid_list in last_new_evidence_ids.values()
        for eid in eid_list
    }
    ordered_changed = [
        item
        for item in sorted(store, key=lambda it: (it.batch_index, it.rank))
        if item.id in unique_ids
    ]
    ordered_ids = [item.id for item in ordered_changed]
    items_added = sum(
        1 for item in ordered_changed if item.batch_index == current_batch_index
    )
    items_retagged = len(ordered_changed) - items_added
    return ordered_ids, items_added, items_retagged


def refinement_verification(state: ResearchState, llm=None) -> ResearchState:
    """Stage 7c node: re-run cross_verification with pinned + new evidence selection."""
    t_start = time.perf_counter()
    previous_report = state.get("verification_report")
    if previous_report is None:
        raise ValueError(
            "ResearchState 'verification_report' is missing or None; cannot run refinement_verification."
        )

    sub_queries = list(state.get("sub_queries") or [])
    store = list(state.get("evidence_store") or [])
    last_new_evidence_ids = dict(state.get("last_new_evidence_ids") or {})
    refinement_plan = list(state.get("refinement_plan") or [])
    iteration_count = int(state.get("iteration_count", 0) or 0)
    fingerprints = list(state.get("trigger_fingerprints") or [])
    prior_timings = dict(state.get("round_timings") or {})
    history = list(state.get("refinement_history") or [])
    claims_before = list(state.get("last_claims_before") or snapshot_claims(previous_report))
    kept_items = list(state.get("last_refinement_kept_items") or [])
    dropped_items = list(state.get("last_refinement_dropped_items") or [])

    status_counts_before = count_claim_statuses(previous_report)
    new_batch_index = iteration_count + 1
    new_ids, items_added, items_retagged = _collect_round_evidence_stats(
        store,
        last_new_evidence_ids,
        new_batch_index,
    )

    selected_items, selection_diagnostics = select_for_reverification_with_diagnostics(
        store=store,
        original_sub_queries=sub_queries,
        previous_report=previous_report,
        last_new_evidence_ids=last_new_evidence_ids,
        raw_query=state.get("raw_query", "") or "",
    )
    shown_ids = selection_diagnostics["shown_to_verifier_ids"]
    stability_pin_ids = selection_diagnostics["stability_pinned_ids"]
    new_evidence_pin_ids = selection_diagnostics["new_evidence_pinned_ids"]
    organization_pin_ids = selection_diagnostics["organization_pinned_ids"]
    open_issues_before = count_open_issues_with_history(
        previous_report, sub_queries, history, through_iteration=iteration_count,
        raw_query=state.get("raw_query", "") or "",
    )
    uncovered_before, contradicted_before = report_regression_components(
        previous_report, sub_queries, history, through_iteration=iteration_count
    )
    logger.info(
        "cross_verification re-verification shown_to_verifier=%s stability_pinned=%s new_evidence_pinned=%s organization_pinned=%s open_issues_before=%d",
        shown_ids,
        stability_pin_ids,
        new_evidence_pin_ids,
        organization_pin_ids,
        open_issues_before,
    )

    try:
        verified_state = cross_verification(
            state,
            llm=llm,
            selected_items=selected_items,
            pinned_ids=[*stability_pin_ids, *new_evidence_pin_ids, *organization_pin_ids],
        )
        new_report = verified_state["verification_report"]
    except Exception as exc:
        elapsed_s = round(time.perf_counter() - t_start, 3)
        timings = {**prior_timings, "reverification": elapsed_s}
        record = RefinementRecord(
            iteration=new_batch_index,
            queries=[rq.query for rq in refinement_plan],
            triggers_addressed=list(dict.fromkeys(rq.target_sub_query for rq in refinement_plan)),
            new_evidence_ids=new_ids,
            items_added=items_added,
            items_retagged=items_retagged,
            trigger_fingerprint=fingerprints[-1] if fingerprints else "",
            status_counts_before=status_counts_before,
            status_counts_after=status_counts_before,
            timings=timings,
            kept_items=kept_items,
            dropped_items=dropped_items,
            claims_before=claims_before,
            claims_after=claims_before,
            open_issues_before=open_issues_before,
            uncovered_count_before=uncovered_before,
            contradicted_count_before=contradicted_before,
            uncovered_count_after=uncovered_before,
            contradicted_count_after=contradicted_before,
            final_rating=previous_report.overall_reliability,
            shown_to_verifier_ids=shown_ids,
            stability_pinned_ids=stability_pin_ids,
            new_evidence_pinned_ids=new_evidence_pin_ids,
            organization_pinned_ids=organization_pin_ids,
            stop_reason="reverification_failed",
        )
        logger.info(
            "refinement_verification completed in %.3fs: STOP (reverification_failed).",
            elapsed_s,
        )
        logger.warning(
            "refinement_verification failed in %.3fs: STOP (reverification_failed) - %s",
            elapsed_s,
            exc,
        )
        return finalize_refinement_stop({
            **state,
            "verification_report": previous_report,
            "refinement_history": [*history, record],
            "round_timings": timings,
            "verification_warnings": verification_warnings_for(previous_report),
        }, "reverification_failed")

    elapsed_s = round(time.perf_counter() - t_start, 3)
    timings = {**prior_timings, "reverification": elapsed_s}
    status_counts_after = count_claim_statuses(new_report)
    llm_rating = verified_state.get("llm_reliability_rating")
    record = RefinementRecord(
        iteration=new_batch_index,
        queries=[rq.query for rq in refinement_plan],
        triggers_addressed=list(dict.fromkeys(rq.target_sub_query for rq in refinement_plan)),
        new_evidence_ids=new_ids,
        items_added=items_added,
        items_retagged=items_retagged,
        trigger_fingerprint=fingerprints[-1] if fingerprints else "",
        status_counts_before=status_counts_before,
        status_counts_after=status_counts_after,
        timings=timings,
        kept_items=kept_items,
        dropped_items=dropped_items,
        claims_before=claims_before,
        claims_after=snapshot_claims(new_report),
        open_issues_before=open_issues_before,
        uncovered_count_before=uncovered_before,
        contradicted_count_before=contradicted_before,
        llm_rating=llm_rating,
        final_rating=new_report.overall_reliability,
        shown_to_verifier_ids=shown_ids,
        stability_pinned_ids=stability_pin_ids,
        new_evidence_pinned_ids=new_evidence_pin_ids,
        organization_pinned_ids=organization_pin_ids,
        stop_reason=None,
    )
    uncovered_after, contradicted_after = report_regression_components(
        new_report,
        sub_queries,
        [*history, record],
        through_iteration=new_batch_index,
    )
    record = record.model_copy(update={
        "uncovered_count_after": uncovered_after,
        "contradicted_count_after": contradicted_after,
    })

    logger.info(
        "refinement_verification completed in %.3fs: iteration=%d, reliability=%s.",
        elapsed_s,
        new_batch_index,
        new_report.overall_reliability if new_report else "N/A",
    )
    return {
        **state,
        "verification_report": new_report,
        "iteration_count": new_batch_index,
        "refinement_history": [*history, record],
        "round_timings": timings,
        "stop_reason": None,
        "verification_warnings": verification_warnings_for(new_report),
    }
