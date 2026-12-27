"""Stage 7c Refinement Search node: search, rank new batch, tag, and merge."""

import concurrent.futures
import logging
import time
from typing import Callable, Collection, Optional, Sequence

from research_agent import refinement_config
from research_agent.evidence_models import EvidenceInput, EvidenceItem as StoreEvidenceItem, VerificationReport
from research_agent.nodes.evidence_store import (
    _merge_unique,
    adapt_deep_results,
    add_evidence,
    extract_domain,
    normalize_url,
)
from research_agent.nodes.hybrid_retrieval import hybrid_retrieval
from research_agent.nodes.search_tracks import (
    SearchTracksError,
    get_tavily_client,
    search_single_track,
)
from research_agent.nodes.sufficiency_check import finalize_refinement_stop
from research_agent.organization_config import organization_owns_domain, organizations_named_in
from research_agent.refinement_models import RefinementQuery, RefinementRecord
from research_agent.state import EvidenceItem, RankedEvidenceItem, ResearchState
from research_agent.url_rules import is_listing_page

logger = logging.getLogger(__name__)


def count_claim_statuses(report: Optional[VerificationReport]) -> dict[str, int]:
    """Count consistent, contradicted, and single_source claims in a VerificationReport."""
    counts = {"consistent": 0, "contradicted": 0, "single_source": 0}
    if report is None:
        return counts
    for claim in report.claims:
        if claim.status in counts:
            counts[claim.status] += 1
    return counts


def snapshot_claims(report: Optional[VerificationReport]) -> list[dict[str, object]]:
    """Copy claim identity, status, and cited E-IDs into a serializable audit snapshot."""
    if report is None:
        return []
    return [
        {
            "claim": claim.claim,
            "sub_query": claim.sub_query,
            "status": claim.status,
            "cited_ids": sorted(set(claim.supporting_ids + claim.contradicting_ids)),
        }
        for claim in report.claims
    ]


def run_refinement_searches(
    refinement_plan: Sequence[RefinementQuery],
    iteration_count: int,
    client=None,
) -> list[EvidenceItem]:
    """Execute refinement queries concurrently via search_single_track with non-colliding IDs.

    Track IDs use ``100 * (iteration_count + 1) + query_index`` so they never
    collide with initial tracks (0..N-1) or earlier refinement rounds.
    Continues with survivors on partial failure; raises SearchTracksError if all fail.
    """
    if not refinement_plan:
        return []

    tavily_client = get_tavily_client(client=client)
    track_offset = 100 * (int(iteration_count) + 1)
    max_workers = min(len(refinement_plan), 5)

    track_results: dict[int, list[EvidenceItem]] = {}
    errors: list[tuple[int, str, Exception]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_track = {
            executor.submit(
                search_single_track,
                rq.query,
                track_offset + idx,
                client=tavily_client,
            ): (idx, track_offset + idx, rq.query)
            for idx, rq in enumerate(refinement_plan)
        }

        for future in concurrent.futures.as_completed(future_to_track):
            idx, track_id, query_text = future_to_track[future]
            try:
                track_results[idx] = future.result()
            except Exception as exc:
                logger.warning(
                    "Refinement search track %d failed for query '%s': %s",
                    track_id,
                    query_text,
                    exc,
                )
                errors.append((track_id, query_text, exc))

    if len(errors) == len(refinement_plan):
        details = "; ".join(f"Track {tid} ('{q}'): {err}" for tid, q, err in errors)
        raise SearchTracksError(
            f"All {len(refinement_plan)} refinement search tracks failed. Details: {details}"
        )

    merged: list[EvidenceItem] = []
    for idx in sorted(track_results.keys()):
        merged.extend(track_results[idx])
    return merged


def _order_for_cap(
    items: Sequence[RankedEvidenceItem],
    organizations: Sequence[str],
    stored_urls: Collection[str] = (),
) -> tuple[list[RankedEvidenceItem], list[RankedEvidenceItem]]:
    """Order one query's items for its cap: named organizations first, then by semantic score.

    Pages already in the store come last and use none of an organization's places, so they
    cannot push out a new page. Returns the ordered items and those beyond
    REFINEMENT_MAX_PER_ORGANIZATION.
    """
    by_score = sorted(items, key=lambda item: -float(item.get("semantic_score", 0.0)))
    owned: list[RankedEvidenceItem] = []
    others: list[RankedEvidenceItem] = []
    stored: list[RankedEvidenceItem] = []
    over_cap: list[RankedEvidenceItem] = []
    counts = dict.fromkeys(organizations, 0)
    for item in by_score:
        url = normalize_url(item.get("source_url", ""))
        if url in stored_urls:
            stored.append(item)
            continue
        domain = extract_domain(url)
        owner = next((org for org in organizations if organization_owns_domain(org, domain)), None)
        if owner is None:
            others.append(item)
        elif counts[owner] < refinement_config.REFINEMENT_MAX_PER_ORGANIZATION:
            counts[owner] += 1
            owned.append(item)
        else:
            over_cap.append(item)
    return [*owned, *others, *stored], over_cap


def _rank_new_batch_with_diagnostics(
    results: Sequence[EvidenceItem],
    refinement_plan: Sequence[RefinementQuery],
    embedding_model=None,
    bm25_cls=None,
    organizations: Sequence[str] = (),
    stored_urls: Collection[str] = (),
) -> tuple[list[RankedEvidenceItem], list[dict[str, object]]]:
    """Rank, threshold, cap, and interleave new results with per-item diagnostics.

    Each refinement query's results are scored against that query's own text
    via hybrid_retrieval, then interleaved across queries (all rank-1 items
    first, then all rank-2 items, etc., in plan order) with sequential batch ranks.
    """
    if not results or not refinement_plan:
        return [], []

    by_query: dict[str, list[EvidenceItem]] = {}
    for item in results:
        sq = item.get("sub_query", "")
        by_query.setdefault(sq, []).append(item)

    per_query_ranked: list[list[RankedEvidenceItem]] = []
    dropped_items: list[dict[str, object]] = []
    for rq in refinement_plan:
        query_items = by_query.get(rq.query, [])
        if not query_items:
            continue
        hr_out = hybrid_retrieval(
            {"raw_query": rq.query, "evidence": query_items},  # type: ignore[arg-type]
            embedding_model=embedding_model,
            bm25_cls=bm25_cls,
        )
        scored_items = hr_out.get("ranked_evidence", [])
        eligible: list[RankedEvidenceItem] = []
        for item in scored_items:
            score = float(item.get("semantic_score", 0.0))
            is_singleton_score = len(query_items) == 1 and score == 1.0
            if score < refinement_config.REFINEMENT_MIN_SEMANTIC_SCORE and not is_singleton_score:
                dropped_items.append(_item_score_record(rq.query, item, "below_semantic_threshold"))
            else:
                eligible.append(item)
        eligible, over_organization_cap = _order_for_cap(eligible, organizations, stored_urls)
        dropped_items.extend(
            _item_score_record(rq.query, item, "over_organization_cap") for item in over_organization_cap
        )
        kept = eligible[: refinement_config.REFINEMENT_TOP_N_PER_QUERY]
        for item in eligible[refinement_config.REFINEMENT_TOP_N_PER_QUERY :]:
            dropped_items.append(_item_score_record(rq.query, item, "over_per_query_cap"))
        per_query_ranked.append(kept)

    if not per_query_ranked:
        return [], dropped_items

    interleaved: list[RankedEvidenceItem] = []
    max_len = max(len(lst) for lst in per_query_ranked)
    batch_rank = 0
    for pos in range(max_len):
        for ranked_list in per_query_ranked:
            if pos < len(ranked_list):
                batch_rank += 1
                interleaved.append({**ranked_list[pos], "rank": batch_rank})
    kept_items = [
        _item_score_record(item.get("sub_query", ""), item, "kept")
        for item in interleaved
    ]
    return interleaved, [*kept_items, *dropped_items]


def _item_score_record(query: str, item: dict, disposition: str) -> dict[str, object]:
    """Return a concise, serializable record for CLI/audit history (score None if never scored)."""
    score = item.get("semantic_score")
    return {
        "query": query,
        "url": item.get("source_url", ""),
        "title": item.get("title", ""),
        "semantic_score": None if score is None else float(score),
        "disposition": disposition,
    }


def rank_new_batch(
    results: Sequence[EvidenceItem],
    refinement_plan: Sequence[RefinementQuery],
    embedding_model=None,
    bm25_cls=None,
) -> list[RankedEvidenceItem]:
    """Rank and filter new results, retaining at most three per refinement query."""
    ranked, _diagnostics = _rank_new_batch_with_diagnostics(
        results,
        refinement_plan,
        embedding_model=embedding_model,
        bm25_cls=bm25_cls,
    )
    return ranked


def tag_target_sub_query(
    items: Sequence[EvidenceInput],
    query_to_target: dict[str, str],
) -> list[EvidenceInput]:
    """Append each refinement item's target_sub_query to its matched_sub_queries.

    Keeps the original refinement query text (provenance) and adds the
    corresponding original target_sub_query (coverage) without duplicates.
    """
    tagged: list[EvidenceInput] = []
    for item in items:
        target_tags = [
            query_to_target[q]
            for q in item.matched_sub_queries
            if q in query_to_target and query_to_target[q]
        ]
        merged_queries = _merge_unique(list(item.matched_sub_queries), target_tags)
        tagged.append(item.model_copy(update={"matched_sub_queries": merged_queries}))
    return tagged


def merge_new_evidence(
    store: Sequence[StoreEvidenceItem],
    tagged_items: Sequence[EvidenceInput],
    batch_index: int,
    clock: Optional[Callable[[], str]] = None,
) -> list[StoreEvidenceItem]:
    """Merge tagged refinement items into the store directly via add_evidence."""
    return add_evidence(store, tagged_items, batch_index=batch_index, clock=clock)


def detect_evidence_changes(
    before_store: Sequence[StoreEvidenceItem],
    after_store: Sequence[StoreEvidenceItem],
    refinement_plan: Sequence[RefinementQuery],
) -> tuple[dict[str, list[str]], int, int]:
    """Diff store snapshots before/after merge to compute changed E-IDs and counts.

    An item counts as changed if it is new (received a new E-ID) or is an
    existing item that gained a new target_sub_query tag or new text.
    """
    before_tags = {item.id: set(item.matched_sub_queries) for item in before_store}
    existing_ids = set(before_tags.keys())
    before_text = {item.id: item.content for item in before_store}
    target_tags = {rq.target_sub_query for rq in refinement_plan}

    items_added = 0
    items_retagged = 0
    for item in after_store:
        if item.id not in existing_ids:
            items_added += 1
        else:
            gained_targets = (set(item.matched_sub_queries) - before_tags[item.id]) & target_tags
            if gained_targets or item.content != before_text[item.id]:
                items_retagged += 1

    last_new_evidence_ids: dict[str, list[str]] = {}
    for rq in refinement_plan:
        matching_ids: list[str] = []
        for item in after_store:
            if rq.query not in item.matched_sub_queries:
                continue
            if item.id not in existing_ids:
                matching_ids.append(item.id)
            elif (
                rq.target_sub_query in item.matched_sub_queries
                and rq.target_sub_query not in before_tags[item.id]
            ) or item.content != before_text[item.id]:
                matching_ids.append(item.id)
        last_new_evidence_ids[rq.query] = matching_ids

    return last_new_evidence_ids, items_added, items_retagged


def refinement_search(
    state: ResearchState,
    client=None,
    embedding_model=None,
    bm25_cls=None,
    clock: Optional[Callable[[], str]] = None,
) -> ResearchState:
    """Stage 7c node: search refinement queries, rank new batch, tag, and merge."""
    t_start = time.perf_counter()
    refinement_plan = list(state.get("refinement_plan") or [])
    sub_queries = list(state.get("sub_queries") or [])
    existing_store = list(state.get("evidence_store") or [])
    iteration_count = int(state.get("iteration_count", 0) or 0)
    raw_report = state.get("verification_report")
    prior_timings = dict(state.get("round_timings") or {})
    if raw_report is None:
        raise ValueError("ResearchState 'verification_report' is missing or None; cannot search refinement queries.")

    if not refinement_plan:
        elapsed_s = round(time.perf_counter() - t_start, 3)
        logger.info("refinement_search completed in %.3fs: STOP (search_failed - empty plan).", elapsed_s)
        return finalize_refinement_stop({
            **state,
            "round_timings": {**prior_timings, "search": elapsed_s},
        }, "search_failed")

    try:
        raw_results = run_refinement_searches(
            refinement_plan,
            iteration_count=iteration_count,
            client=client,
        )
    except Exception as exc:
        elapsed_s = round(time.perf_counter() - t_start, 3)
        logger.info("refinement_search completed in %.3fs: STOP (search_failed).", elapsed_s)
        logger.warning("refinement_search failed in %.3fs: %s", elapsed_s, exc)
        return finalize_refinement_stop({
            **state,
            "round_timings": {**prior_timings, "search": elapsed_s},
        }, "search_failed")

    listing_pages = [item for item in raw_results if is_listing_page(item.get("source_url", ""))]
    results = [item for item in raw_results if item not in listing_pages]
    ranked_batch, item_diagnostics = _rank_new_batch_with_diagnostics(
        results,
        refinement_plan,
        embedding_model=embedding_model,
        bm25_cls=bm25_cls,
        organizations=organizations_named_in(
            "\n".join([state.get("raw_query", "") or "", *sub_queries, *(rq.query for rq in refinement_plan)])
        ),
        stored_urls={item.normalized_url for item in existing_store},
    )
    adapted_items = adapt_deep_results(
        ranked_batch,
        raw_evidence=results,
        clock=clock,
    )
    query_to_target = {rq.query: rq.target_sub_query for rq in refinement_plan}
    tagged_items = tag_target_sub_query(adapted_items, query_to_target)
    kept_items = [item for item in item_diagnostics if item["disposition"] == "kept"]
    dropped_items = [
        *(_item_score_record(item.get("sub_query", ""), item, "listing_page") for item in listing_pages),
        *(item for item in item_diagnostics if item["disposition"] != "kept"),
    ]

    batch_index = iteration_count + 1
    updated_store = merge_new_evidence(
        existing_store,
        tagged_items,
        batch_index=batch_index,
        clock=clock,
    )
    last_new_evidence_ids, items_added, items_retagged = detect_evidence_changes(
        existing_store,
        updated_store,
        refinement_plan,
    )
    last_changed_count = items_added + items_retagged
    elapsed_s = round(time.perf_counter() - t_start, 3)
    timings = {**prior_timings, "search": elapsed_s}

    if last_changed_count == 0:
        new_iteration = iteration_count + 1
        fingerprints = list(state.get("trigger_fingerprints") or [])
        status_counts = count_claim_statuses(raw_report)
        record = RefinementRecord(
            iteration=new_iteration,
            queries=[rq.query for rq in refinement_plan],
            triggers_addressed=list(dict.fromkeys(rq.target_sub_query for rq in refinement_plan)),
            new_evidence_ids=[],
            items_added=0,
            items_retagged=0,
            trigger_fingerprint=fingerprints[-1] if fingerprints else "",
            status_counts_before=status_counts,
            status_counts_after=status_counts,
            timings=timings,
            kept_items=kept_items,
            dropped_items=dropped_items,
            claims_before=snapshot_claims(raw_report),
            claims_after=snapshot_claims(raw_report),
            stop_reason="no_new_evidence",
        )
        history = [*list(state.get("refinement_history") or []), record]
        logger.info(
            "refinement_search completed in %.3fs: STOP (no_new_evidence, all_filtered=%s, kept=%d, dropped=%d).",
            elapsed_s,
            bool(raw_results) and not ranked_batch,
            len(kept_items),
            len(dropped_items),
        )
        return finalize_refinement_stop({
            **state,
            "evidence_store": updated_store,
            "last_new_evidence_ids": last_new_evidence_ids,
            "last_changed_count": 0,
            "iteration_count": new_iteration,
            "refinement_history": history,
            "round_timings": timings,
            "last_refinement_kept_items": kept_items,
            "last_refinement_dropped_items": dropped_items,
            "last_claims_before": snapshot_claims(raw_report),
        }, "no_new_evidence")

    logger.info(
        "refinement_search completed in %.3fs: added=%d, retagged=%d, batch_index=%d.",
        elapsed_s,
        items_added,
        items_retagged,
        batch_index,
    )
    return {
        **state,
        "evidence_store": updated_store,
        "last_new_evidence_ids": last_new_evidence_ids,
        "last_changed_count": last_changed_count,
        "round_timings": timings,
        "last_refinement_kept_items": kept_items,
        "last_refinement_dropped_items": dropped_items,
        "last_claims_before": snapshot_claims(raw_report),
        "stop_reason": None,
    }
