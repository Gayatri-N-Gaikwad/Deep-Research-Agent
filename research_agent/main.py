"""Command Line Interface for running the LangGraph Research Pipeline."""

from collections import Counter
import importlib
import logging
import os
import re
import sys
import time
from typing import Any, Callable, Optional

from dotenv import load_dotenv

from research_agent.answer_models import FinalAnswer
from research_agent.graph import build_graph, get_graph_invoke_config
from research_agent.nodes.evidence_store import normalize_url
from research_agent.nodes.llm_providers import PROVIDER_REGISTRY
from research_agent.nodes.planner import PlannerError
from research_agent.nodes.sufficiency_check import (
    NOT_REVERIFIED_DETAIL,
    latest_report_round,
    normalize_sub_query,
)
from research_agent.redaction import RedactingFormatter, redact
from research_agent.state import create_initial_state

logger = logging.getLogger(__name__)


def _get_hybrid_retrieval_module():
    """Return the hybrid_retrieval module (not the shadowed function on nodes)."""
    return importlib.import_module("research_agent.nodes.hybrid_retrieval")

EXIT_COMMANDS = {"exit", "quit"}

ROUTE_LABELS = {
    "direct": "Direct",
    "shallow": "Shallow",
    "deep": "Deep",
}


class _EmbeddingSessionTracker:
    """Passively instruments get_embedding_model during a CLI session.

    Measures initial cold-load duration on the first Deep query and tracks
    whether subsequent queries reuse the cached singleton without reloading.
    Does not preload or trigger model initialization on its own.
    """

    def __init__(self) -> None:
        self.load_count: int = 0
        self.cache_hit_count: int = 0
        self.initial_load_seconds: Optional[float] = None
        self.last_load_seconds: Optional[float] = None
        self._hr_module = _get_hybrid_retrieval_module()
        self._cached_instance: Any = self._hr_module._CACHED_EMBEDDING_MODEL
        self._orig_get_embedding_model: Optional[Callable[..., Any]] = None

    def __enter__(self) -> "_EmbeddingSessionTracker":
        self._orig_get_embedding_model = self._hr_module.get_embedding_model

        def instrumented_get_embedding_model(model_name: Optional[str] = None) -> Any:
            had_module_cache = self._hr_module._CACHED_EMBEDDING_MODEL is not None
            t0 = time.perf_counter()
            model = self._orig_get_embedding_model(model_name)
            elapsed = time.perf_counter() - t0

            is_same_instance = (
                self._cached_instance is not None
                and model is self._cached_instance
            )
            if is_same_instance or (had_module_cache and self._cached_instance is None):
                self.cache_hit_count += 1
                if self._cached_instance is None:
                    self._cached_instance = model
                logger.info(
                    "Embedding model cache hit (reused instance id=%s in %.3fms, total_loads=%d).",
                    id(model),
                    elapsed * 1000.0,
                    self.load_count,
                )
            else:
                self.load_count += 1
                self.last_load_seconds = elapsed
                if self.initial_load_seconds is None:
                    self.initial_load_seconds = elapsed
                self._cached_instance = model
                logger.info(
                    "Embedding model loaded (instance id=%s, load_time=%.3fs, total_loads=%d).",
                    id(model),
                    elapsed,
                    self.load_count,
                )
            return model

        self._hr_module.get_embedding_model = instrumented_get_embedding_model
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._orig_get_embedding_model is not None:
            self._hr_module.get_embedding_model = self._orig_get_embedding_model
            self._orig_get_embedding_model = None

    def snapshot(self) -> tuple[int, int]:
        """Return (load_count, cache_hit_count) before a query executes."""
        return (self.load_count, self.cache_hit_count)

    def describe_query_usage(self, before: tuple[int, int]) -> str:
        """Return a human-readable embedding cache status string after a query."""
        loads_before, hits_before = before
        if self.load_count > loads_before:
            load_sec = self.last_load_seconds or 0.0
            if loads_before == 0 and self.load_count == 1:
                return f"Loaded on first Deep query in {load_sec:.2f}s (cached for session)"
            return f"Reloaded in {load_sec:.2f}s (total loads: {self.load_count})"

        if self.cache_hit_count > hits_before:
            return "Reused cached instance (0 reloads)"

        if self._cached_instance is not None:
            return "Cached in memory (not invoked on this route; 0 reloads)"

        return "Not loaded (deferred until first Deep query)"


def _shorten_text(text: str, max_len: int = 45) -> str:
    """Truncate long text cleanly with an ellipsis for compact CLI display."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def _store_field(item: Any, field: str, default: Any = None) -> Any:
    """Read a field from either an EvidenceItem model or a plain dict."""
    if isinstance(item, dict):
        return item.get(field, default)
    return getattr(item, field, default)


def _provider_label(provider_name: str) -> str:
    """Format a provider line from the live provider registry configuration."""
    config = PROVIDER_REGISTRY[provider_name]
    return f"{provider_name} ({config.default_model})"


def _normalize_claim_text(text: Any) -> str:
    """Normalize claim casing, whitespace, and spaces immediately before percent signs."""
    normalized = " ".join(str(text or "").split()).casefold()
    return re.sub(r"\s+%", "%", normalized)


def _claim_identity(snapshot: Any) -> tuple[str, str]:
    """Match claim snapshots by normalized sub-query and claim text."""
    return (
        _normalize_claim_text(_store_field(snapshot, "sub_query", "")),
        _normalize_claim_text(_store_field(snapshot, "claim", "")),
    )


def _claim_cited_ids(snapshot: Any) -> tuple[str, ...]:
    """Return stable cited-ID identity for pairing likely reworded claims."""
    return tuple(sorted(_store_field(snapshot, "cited_ids", []) or []))


def _print_claim(claim: Any, indent: str) -> None:
    """Print one claim line with its cited IDs, then its note if there is one."""
    source_kind = _store_field(claim, "source_kind", "none")
    kind_label = "" if source_kind == "none" else f" [{source_kind}]"
    cited = "supporting: " + ",".join(_store_field(claim, "supporting_ids", []) or [])
    contradicting = _store_field(claim, "contradicting_ids", []) or []
    if contradicting:
        cited += " | contradicting: " + ",".join(contradicting)
    status = _store_field(claim, "status", "unknown")
    basis = _store_field(claim, "data_basis", "unknown")
    if basis != "unknown":
        kind_label += f" [{basis}]"
    for organization, support in (_store_field(claim, "organization_support", {}) or {}).items():
        if support != "primary":
            kind_label += f" [{support}: {organization}]"
    print(f"{indent}[{status}]{kind_label} {_store_field(claim, 'claim', '')} ({cited})")
    note = str(_store_field(claim, "note", "") or "").strip()
    if note:
        print(f"{indent}  note: {note}")


def _item_disposition(item: Any) -> str:
    """Describe a kept or dropped search result by its score, or by its reason if never scored."""
    score = _store_field(item, "semantic_score", None)
    if score is None:
        return str(_store_field(item, "disposition", "not scored"))
    return f"semantic_score={score:.3f}"


def _print_discarded_round(result: dict[str, Any], history: list[Any]) -> None:
    """Print what the merged report leaves out: carried conflicts and a partly unused latest round."""
    report = result.get("discarded_verification_report")
    carried = result.get("carried_conflicts", []) or []
    if report is None and not carried:
        return
    print(f"   Carried Conflicts ({len(carried)}):")
    for issue in carried:
        print(
            f"     sub_query={_store_field(issue, 'sub_query', '')} | "
            f"target={_shorten_text(_store_field(issue, 'target', ''))} | "
            f"note: {_store_field(issue, 'detail', '')}"
        )
    if not carried:
        print("     (None)")
    if report is None:
        return

    claims = _store_field(report, "claims", []) or []
    uncovered = _store_field(report, "uncovered_sub_queries", []) or []
    report_round = latest_report_round(history)
    llm_rating = (result.get("llm_ratings_by_round") or {}).get(report_round)
    reliability = _store_field(report, "overall_reliability", "N/A")
    print(f"   Discarded Report (round {report_round}):")
    print(f"     Overall Reliability: {reliability}")
    print(f"     Reliability: {llm_rating or 'N/A'} -> {reliability}")
    print(f"     Claims ({len(claims)}):")
    for claim in claims:
        _print_claim(claim, "       ")
    print(f"     Uncovered Sub-queries ({len(uncovered)}):")
    for sub_query in uncovered:
        print(f"       - {sub_query}")


def _dropped_claim_label(claim: Any, claims_after: list[Any]) -> str:
    """Label a dropped claim; contradictions are resolved per sub-query, as in the gate."""
    if _store_field(claim, "status", "") != "contradicted":
        return "dropped"
    sub_query = normalize_sub_query(_store_field(claim, "sub_query", ""))
    later_statuses = {
        _store_field(later, "status", "")
        for later in claims_after
        if normalize_sub_query(_store_field(later, "sub_query", "")) == sub_query
    }
    if not later_statuses:
        return f"dropped, not resolved: {NOT_REVERIFIED_DETAIL}"
    if "contradicted" in later_statuses:
        return "dropped, sub-query still contradicted"
    return "dropped, resolved"


def _diff_claim_snapshots(before: list[Any], after: list[Any]) -> dict[str, list[Any]]:
    """Diff exact normalized claims, then pair one-to-one rewordings by query and cited IDs."""
    remaining_after = list(range(len(after)))
    remaining_before: list[Any] = []
    for old_claim in before:
        match = next(
            (idx for idx in remaining_after if _claim_identity(old_claim) == _claim_identity(after[idx])),
            None,
        )
        if match is None:
            remaining_before.append(old_claim)
        else:
            remaining_after.remove(match)

    before_groups: dict[tuple[str, tuple[str, ...]], list[Any]] = {}
    after_groups: dict[tuple[str, tuple[str, ...]], list[int]] = {}
    for claim in remaining_before:
        key = (
            _normalize_claim_text(_store_field(claim, "sub_query", "")),
            _claim_cited_ids(claim),
        )
        before_groups.setdefault(key, []).append(claim)
    for idx in remaining_after:
        claim = after[idx]
        key = (
            _normalize_claim_text(_store_field(claim, "sub_query", "")),
            _claim_cited_ids(claim),
        )
        after_groups.setdefault(key, []).append(idx)

    reworded: list[tuple[Any, Any]] = []
    paired_before: set[int] = set()
    paired_after: set[int] = set()
    for key, old_claims in before_groups.items():
        new_indexes = after_groups.get(key, [])
        if len(old_claims) == len(new_indexes):
            for old_claim, new_idx in zip(old_claims, new_indexes):
                reworded.append((old_claim, after[new_idx]))
                paired_before.add(id(old_claim))
                paired_after.add(new_idx)

    return {
        "added": [after[idx] for idx in remaining_after if idx not in paired_after],
        "dropped": [claim for claim in remaining_before if id(claim) not in paired_before],
        "reworded": reworded,
    }


def _display_url(url: Any, limit: int = 110) -> str:
    """Truncate a URL for terminal display without changing stored evidence."""
    value = str(url or "")
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def _build_evidence_id_lookup(
    evidence_store: list[Any],
) -> tuple[dict[str, str], dict[str, str]]:
    """Build normalized-URL and raw-URL lookups to E-IDs from evidence_store."""
    by_norm: dict[str, str] = {}
    by_raw: dict[str, str] = {}
    for item in evidence_store:
        e_id = _store_field(item, "id", "")
        if not e_id:
            continue
        norm = _store_field(item, "normalized_url", "")
        raw_url = _store_field(item, "url", "")
        if not norm and raw_url:
            norm = normalize_url(raw_url)
        if norm and norm not in by_norm:
            by_norm[norm] = e_id
        if raw_url and raw_url not in by_raw:
            by_raw[raw_url] = e_id
    return by_norm, by_raw


def _resolve_evidence_id(
    ranked_item: dict[str, Any],
    by_norm: dict[str, str],
    by_raw: dict[str, str],
) -> Optional[str]:
    """Match a ranked_evidence dict to its E-ID in evidence_store, or None."""
    source_url = ranked_item.get("source_url", "") or ""
    if source_url in by_raw:
        return by_raw[source_url]
    norm = normalize_url(source_url) if source_url else ""
    if norm and norm in by_norm:
        return by_norm[norm]
    return None


def _print_final_answer(answer: FinalAnswer) -> None:
    """Print the checked answer with its confidence, caveats and cited sources."""
    print("\n" + "=" * 60)
    print(" ANSWER")
    print("=" * 60)
    for line in answer.text.splitlines():
        print(f" {line}")
    print(f"\n Confidence: {answer.confidence}")
    if answer.caveats:
        print(f" Caveats ({len(answer.caveats)}):")
        for caveat in answer.caveats:
            print(f"   - {caveat}")
    print(f" Sources ({len(answer.citations)}):")
    for eid, citation in answer.citations.items():
        print(f"   [{eid}] {citation.title or '(No title)'} ({citation.tier})")
        print(f"        {citation.url}")


def _synthesis_label(answer: FinalAnswer) -> str:
    """Say who worded the answer, and with how many tokens."""
    if answer.generator == "direct":
        return "not used (answer from model knowledge)"
    if answer.generator not in PROVIDER_REGISTRY:
        label = f"{answer.generator} (no LLM wording used)"
    else:
        label = _provider_label(answer.generator)
        if answer.template_statements:
            label += f", {len(answer.template_statements)} statement(s) worded by the template"
    return label if answer.token_count is None else f"{label}, {answer.token_count} tokens"


def pretty_print_state(
    result: dict,
    elapsed_seconds: Optional[float] = None,
    embedding_status: Optional[str] = None,
) -> None:
    """Pretty-print the extracted pipeline state to the terminal."""
    difficulty = result.get("difficulty", "N/A")
    route_label = ROUTE_LABELS.get(difficulty, "N/A")
    if difficulty == "shallow" and result.get("direct_confidence") is not None:
        route_label = f"{ROUTE_LABELS['direct']} \u2192 {route_label}"
    if difficulty in ("deep", "shallow"):
        branch = "END" if difficulty == "deep" and result.get("verification_report") is not None else "evidence_store"
    elif difficulty == "direct":
        branch = "direct_answer"
    else:
        branch = "N/A"

    final_answer = result.get("final_answer")
    if final_answer is not None:
        _print_final_answer(final_answer)

    print("\n" + "=" * 60)
    print(" RESEARCH PIPELINE - EXECUTION SUMMARY")
    print("=" * 60)
    print(f" Raw Query:      {result.get('raw_query', '')}")
    print(f" Language:       {result.get('language', 'en')}")
    print(f" Intent:         {result.get('intent', 'N/A')}")
    print(f" Route Selected: {route_label}")
    print(f" Difficulty:     {difficulty}")
    print(f" Branch Reached: {branch}")
    if elapsed_seconds is not None:
        print(f" Query Time:     {elapsed_seconds:.2f}s")
    if embedding_status:
        print(f" Embedding Model:{' '}{embedding_status}")
    print("-" * 60)
    print(" Providers Used:")
    print(f"   - Query Understanding: {_provider_label('groq')}")
    print(f"   - Difficulty Router:   {_provider_label('nvidia_nim')}")
    if result.get("plan"):
        print(f"   - Planner:             {_provider_label('gemini')}")
    if result.get("answer"):
        print(f"   - Direct Answer:       {_provider_label('groq')}")
    if result.get("ranked_evidence"):
        print("   - Hybrid Retrieval:    local (IndicSBERT + BM25Okapi RRF)")
    if result.get("verification_report") is not None:
        print(f"   - Cross Verification:  {_provider_label('groq')}")
    if result.get("refinement_history"):
        print(f"   - Refinement Loop:     {_provider_label('groq')} + Tavily")
    if final_answer is not None:
        print(f"   - Synthesis:           {_synthesis_label(final_answer)}")
    print("-" * 60)

    entities = result.get("entities", [])
    print(f" Entities ({len(entities)}):")
    if entities:
        for ent in entities:
            print(f"   - {ent}")
    else:
        print("   (None identified)")

    constraints = result.get("constraints", [])
    print(f" Constraints ({len(constraints)}):")
    if constraints:
        for c in constraints:
            print(f"   - {c}")
    else:
        print("   (None)")

    plan = result.get("plan")
    if plan:
        print("-" * 60)
        print(f" Research Plan:\n   {plan}")

    answer = result.get("answer")
    if answer:
        print("-" * 60)
        print(f" Direct Answer:\n   {answer}")

    sub_queries = result.get("sub_queries", [])
    if sub_queries:
        print(f" Sub-queries ({len(sub_queries)}):")
        for sq in sub_queries:
            print(f"   - {sq}")

    evidence = result.get("evidence", [])
    if evidence:
        print("-" * 60)
        print(f" Evidence Collected ({len(evidence)} total items):")
        track_counts = Counter(item["track_id"] for item in evidence)
        for track_id in sorted(track_counts.keys()):
            print(f"   - Track {track_id}: {track_counts[track_id]} items")

    evidence_store = result.get("evidence_store", []) or []
    if difficulty in ("shallow", "deep") and (difficulty == "deep" or evidence or evidence_store):
        print("-" * 60)
        if difficulty == "deep":
            first_pass_count = sum(1 for item in evidence_store if _store_field(item, "batch_index", 0) == 0)
            refinement_count = sum(1 for item in evidence_store if _store_field(item, "batch_index", 0) > 0)
            print(
                f" Evidence Store ({first_pass_count} first pass + {refinement_count} refinement = "
                f"{len(evidence_store)}):"
            )
        else:
            print(f" Evidence Store ({len(evidence)} raw -> {len(evidence_store)} kept):")
        if difficulty == "deep":
            matched_set = {
                sq
                for item in evidence_store
                for sq in (_store_field(item, "matched_sub_queries", []) or [])
            }
            matched_sq_count = sum(1 for sq in sub_queries if sq in matched_set)
            print(f"   Sub-queries matched: {matched_sq_count} of {len(sub_queries)}")
        for item in evidence_store:
            e_id = _store_field(item, "id", "?")
            domain = _store_field(item, "domain", "") or "-"
            title = _store_field(item, "title", "") or "(No title)"
            url = _store_field(item, "url", "") or "(No URL)"
            shown_url = _display_url(url) if difficulty == "deep" else url
            print(f"   {e_id} [{domain}] {title} ({shown_url})")
            if difficulty == "deep":
                track_ids = _store_field(item, "track_ids", []) or []
                matched_sqs = _store_field(item, "matched_sub_queries", []) or []
                short_sqs = [_shorten_text(sq) for sq in matched_sqs]
                print(f"      track_ids={track_ids} | matched_sub_queries={short_sqs}")

    ranked_evidence = result.get("ranked_evidence", [])
    if ranked_evidence:
        by_norm, by_raw = _build_evidence_id_lookup(evidence_store)
        missing_count = 0
        resolved_ids: list[str] = []
        for item in ranked_evidence:
            matched_id = _resolve_evidence_id(item, by_norm, by_raw)
            if matched_id is None:
                missing_count += 1
                resolved_ids.append("-")
            else:
                resolved_ids.append(matched_id)

        print("-" * 60)
        print(f" Ranked Evidence ({len(ranked_evidence)} deduplicated items):")
        print("   (Note: shows the first pass only)")
        for item, e_id in zip(ranked_evidence[:5], resolved_ids[:5]):
            title = item.get("title") or "(No title)"
            url = item.get("source_url") or "(No URL)"
            rrf_score = item.get("rrf_score", 0.0)
            bm25_rank = item.get("bm25_rank", "-")
            semantic_rank = item.get("semantic_rank", "-")
            rank_num = item.get("rank", "-")
            print(
                f"   #{rank_num} [{e_id}] [RRF={rrf_score:.6f} | BM25 rk={bm25_rank} | "
                f"Sem rk={semantic_rank}] {title} ({_display_url(url)})"
            )
        if len(ranked_evidence) > 5:
            print(f"   ... and {len(ranked_evidence) - 5} more ranked item(s)")
        if missing_count > 0:
            print(f"   {missing_count} ranked item(s) missing from the store")

    verification_report = result.get("verification_report")
    if difficulty == "deep" and verification_report is not None:
        overall_reliability = _store_field(verification_report, "overall_reliability", "N/A")
        claims = _store_field(verification_report, "claims", []) or []
        conflicts = _store_field(verification_report, "conflicts", []) or []
        uncovered = _store_field(verification_report, "uncovered_sub_queries", []) or []

        print("-" * 60)
        print(" Verification Report:")
        print(f"   Overall Reliability: {overall_reliability}")
        for sub_query, source_round in (result.get("report_source_rounds") or {}).items():
            print(f"   Claims from round {source_round}: {sub_query}")
        print(
            "   Reliability: "
            f"{result.get('llm_reliability_rating') or 'N/A'} -> {overall_reliability}"
        )
        report_caveat = result.get("verification_report_caveat")
        if report_caveat:
            print(f"   Report Caveat: {report_caveat}")
        print(f"   Claims ({len(claims)}):")
        if claims:
            for claim in claims:
                _print_claim(claim, "     ")
        else:
            print("     (None)")
        verification_warnings = result.get("verification_warnings", []) or []
        if verification_warnings:
            print(f"   Verification Warnings ({len(verification_warnings)}):")
            for warning in verification_warnings:
                print(f"     - {warning}")
        else:
            print("   Verification Warnings (0): (None)")
        print(f"   Conflicts ({len(conflicts)}):")
        if conflicts:
            for conflict in conflicts:
                print(f"     - {conflict}")
        else:
            print("     (None)")
        print(f"   Uncovered Sub-queries ({len(uncovered)}):")
        if uncovered:
            for sq in uncovered:
                print(f"     - {sq}")
        else:
            print("     (None)")

    stop_reason = result.get("stop_reason")
    refinement_history = result.get("refinement_history", []) or []
    unresolved_issues = result.get("unresolved_issues", []) or []
    if difficulty == "deep" and (stop_reason is not None or refinement_history or unresolved_issues):
        iteration_count = result.get("iteration_count", 0)
        print("-" * 60)
        print(" Refinement:")
        print(f"   Stop Reason:          {stop_reason or 'N/A'}")
        print(f"   Completed Iterations: {iteration_count}")
        first_pass_timings = result.get("first_pass_timings", {}) or {}
        if first_pass_timings:
            print(
                "   First-Pass Timings (s): "
                f"search={first_pass_timings.get('search', '-')}, "
                f"verification={first_pass_timings.get('verification', '-')}"
            )
        if not refinement_history and iteration_count == 0 and stop_reason == "sufficient":
            print("   Loop did not run (stopped at first sufficiency gate: sufficient).")
        elif refinement_history:
            print(f"   Rounds ({len(refinement_history)}):")
            for rec in refinement_history:
                rec_iter = _store_field(rec, "iteration", "?")
                rec_queries = _store_field(rec, "queries", []) or []
                rec_added = _store_field(rec, "items_added", 0)
                rec_retagged = _store_field(rec, "items_retagged", 0)
                rec_before = _store_field(rec, "status_counts_before", {}) or {}
                rec_after = _store_field(rec, "status_counts_after", {}) or {}
                rec_timings = _store_field(rec, "timings", {}) or {}
                llm_rating = _store_field(rec, "llm_rating", None)
                final_rating = _store_field(rec, "final_rating", None)
                rec_stop = _store_field(rec, "stop_reason", None)
                stop_suffix = f" | stop_reason={rec_stop}" if rec_stop else ""
                shown_ids = _store_field(rec, "shown_to_verifier_ids", []) or []
                stability_pins = _store_field(rec, "stability_pinned_ids", []) or []
                new_pins = _store_field(rec, "new_evidence_pinned_ids", []) or []
                open_before = _store_field(rec, "open_issues_before", 0)
                print(
                    f"     Round {rec_iter}: items_added={rec_added}, items_retagged={rec_retagged}{stop_suffix}"
                )
                print(f"       Queries: {rec_queries}")
                shown_text = ", ".join(shown_ids) if shown_ids else "(none)"
                print(f"       Shown to verifier: {shown_text}")
                print(f"       Stability pinned: {', '.join(stability_pins) or '(none)'}")
                print(f"       New-evidence pinned: {', '.join(new_pins) or '(none)'}")
                organization_pins = _store_field(rec, "organization_pinned_ids", []) or []
                print(f"       Organization pinned: {', '.join(organization_pins) or '(none)'}")
                print(f"       Open issues before: {open_before}")
                if llm_rating or final_rating:
                    print(f"       Reliability: {llm_rating or 'N/A'} -> {final_rating or 'N/A'}")
                claims_before = _store_field(rec, "claims_before", []) or []
                claims_after = _store_field(rec, "claims_after", []) or []
                claim_diff = _diff_claim_snapshots(claims_before, claims_after)
                added_claims = claim_diff["added"]
                dropped_claims = claim_diff["dropped"]
                reworded_claims = claim_diff["reworded"]
                if added_claims:
                    print("       Claims added:")
                    for claim in added_claims:
                        print(f"         + [{_store_field(claim, 'sub_query', '')}] {_store_field(claim, 'claim', '')}")
                if dropped_claims:
                    print("       Claims dropped:")
                    for claim in dropped_claims:
                        dropped_label = _dropped_claim_label(claim, claims_after)
                        print(f"         - [{dropped_label}] [{_store_field(claim, 'sub_query', '')}] {_store_field(claim, 'claim', '')}")
                if reworded_claims:
                    print("       Claims reworded:")
                    for old_claim, new_claim in reworded_claims:
                        print(
                            f"         ~ [{_store_field(new_claim, 'sub_query', '')}] "
                            f"{_store_field(old_claim, 'claim', '')} -> {_store_field(new_claim, 'claim', '')}"
                        )
                if not (added_claims or dropped_claims or reworded_claims):
                    print("       Claims added/dropped: none")
                kept_items = _store_field(rec, "kept_items", []) or []
                dropped_items = _store_field(rec, "dropped_items", []) or []
                for disposition, items in (("Kept", kept_items), ("Dropped", dropped_items)):
                    if items:
                        details = [
                            f"{_display_url(_store_field(item, 'url', ''))} ({_item_disposition(item)})"
                            for item in items
                        ]
                        print(f"       {disposition} items: " + "; ".join(details))
                print(f"       Status counts: before={rec_before} -> after={rec_after}")
                print(
                    "       Durations (s): "
                    f"planner={rec_timings.get('planner', '-')}, "
                    f"search={rec_timings.get('search', '-')}, "
                    f"reverification={rec_timings.get('reverification', '-')}"
                )
        print(f"   Unresolved Issues ({len(unresolved_issues)}):")
        if unresolved_issues:
            for issue in unresolved_issues:
                i_type = _store_field(issue, "type", "?")
                if _store_field(issue, "detail", "") == NOT_REVERIFIED_DETAIL:
                    i_type = NOT_REVERIFIED_DETAIL
                i_sq = _store_field(issue, "sub_query", "")
                i_target = _store_field(issue, "target", "")
                print(f"     [{i_type}] sub_query={i_sq} | target={_shorten_text(i_target)}")
                if i_type in ("forecast_only", "missing_organization", "misattributed_source", "unanswered_part"):
                    print(f"       {_store_field(issue, 'detail', '')}")
        else:
            print("     (None)")
        _print_discarded_round(result, refinement_history)

    print("=" * 60 + "\n")


def run_cli_session(
    app=None,
    input_fn: Callable[[str], str] = input,
) -> dict[str, Any]:
    """Run an interactive, persistent CLI session until exit/quit/Ctrl+C/EOF.

    Compiles the LangGraph workflow once per session and relies on lazy
    singleton initialization of IndicSBERT in hybrid_retrieval so the model is
    loaded at most once on the first Deep query and reused thereafter.

    Args:
        app: Optional pre-compiled LangGraph runnable (defaults to build_graph()).
        input_fn: Input callable for reading user queries (default: built-in input).

    Returns:
        Session summary metrics dictionary (queries_processed, queries_failed,
        embedding_load_count, embedding_cache_hits, initial_model_load_seconds).
    """
    print("=" * 40)
    print("       DEEP RESEARCH AGENT")
    print("=" * 40)
    print("\nInitializing system...")
    print("Compiling research graph...")

    compile_start = time.perf_counter()
    compiled_app = app if app is not None else build_graph()
    compile_elapsed = time.perf_counter() - compile_start
    logger.info("Compiled research graph in %.3fs.", compile_elapsed)

    print("Embedding model configured for lazy loading on first Deep query.")
    print("\nSystem ready!")

    queries_processed = 0
    queries_failed = 0
    has_run_query = False

    with _EmbeddingSessionTracker() as tracker:
        while True:
            if not has_run_query:
                print("\nEnter your research query (or type 'exit' to quit):\n")
            else:
                print("\n" + "-" * 40)
                print("\nEnter your next research query:\n")

            try:
                raw_input = input_fn("Query: ")
            except (EOFError, KeyboardInterrupt):
                print("\n\nShutting down Deep Research Agent.\nGoodbye!")
                break

            user_query = raw_input.strip()
            if not user_query:
                print("Query cannot be empty. Please enter a research query (or type 'exit' to quit).")
                continue

            if user_query.lower() in EXIT_COMMANDS:
                print("\nShutting down Deep Research Agent.\nGoodbye!")
                break

            has_run_query = True
            print(f'\nProcessing query: "{user_query}"...')

            initial_state = create_initial_state(user_query)
            usage_before = tracker.snapshot()
            query_start = time.perf_counter()

            try:
                final_state = compiled_app.invoke(
                    initial_state,
                    config=get_graph_invoke_config(),
                )
            except KeyboardInterrupt:
                print("\n\nQuery interrupted. Shutting down Deep Research Agent.\nGoodbye!")
                break
            except Exception as exc:
                query_elapsed = time.perf_counter() - query_start
                queries_failed += 1
                embedding_status = tracker.describe_query_usage(usage_before)
                logger.error(
                    "Query failed after %.2fs (%s): %s",
                    query_elapsed,
                    embedding_status,
                    exc,
                )
                headline = (
                    "Planning Error: could not split this query into sub-queries. No research was run"
                    if isinstance(exc, PlannerError)
                    else "Pipeline Error"
                )
                print(
                    f"\n{headline} ({query_elapsed:.2f}s): {redact(str(exc))}\n"
                    f"Embedding Model: {embedding_status}\n"
                    "You can enter another query or type 'exit' to quit.",
                    file=sys.stderr,
                )
                continue

            query_elapsed = time.perf_counter() - query_start
            queries_processed += 1
            embedding_status = tracker.describe_query_usage(usage_before)
            route_label = ROUTE_LABELS.get(final_state.get("difficulty", ""), "N/A")

            logger.info(
                "Query completed in %.2fs | route=%s | embedding=%s",
                query_elapsed,
                route_label,
                embedding_status,
            )
            try:
                pretty_print_state(
                    final_state,
                    elapsed_seconds=query_elapsed,
                    embedding_status=embedding_status,
                )
            except Exception as exc:
                logger.warning(
                    "Could not print the query summary (%s): %s", type(exc).__name__, exc
                )

        return {
            "queries_processed": queries_processed,
            "queries_failed": queries_failed,
            "embedding_load_count": tracker.load_count,
            "embedding_cache_hits": tracker.cache_hit_count,
            "initial_model_load_seconds": tracker.initial_load_seconds,
        }


def _configure_cli_encoding() -> None:
    """Print UTF-8 so titles outside the Windows code page (e.g. Hindi) cannot crash the CLI."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _configure_cli_logging() -> None:
    """Configure the package logger at INFO for interactive CLI runs without touching root."""
    pkg_logger = logging.getLogger("research_agent")
    pkg_logger.setLevel(logging.INFO)
    if not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(RedactingFormatter("[%(levelname)s] %(message)s"))
        pkg_logger.addHandler(handler)


def main() -> None:
    """Main CLI entry point."""
    _configure_cli_encoding()
    load_dotenv()

    required_keys = ["GROQ_API_KEY", "NVIDIA_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY"]
    missing = [k for k in required_keys if not os.getenv(k)]
    if missing:
        print(
            f"ERROR: Missing environment variable(s): {', '.join(missing)}\n"
            "Please ensure these keys are set in your environment or in a .env file.",
            file=sys.stderr,
        )
        sys.exit(1)

    _configure_cli_logging()
    run_cli_session()


if __name__ == "__main__":
    main()
