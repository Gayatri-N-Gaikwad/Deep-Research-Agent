"""Command Line Interface for running the LangGraph Research Pipeline."""

from collections import Counter
import importlib
import logging
import os
import sys
import time
from typing import Any, Callable, Optional

from dotenv import load_dotenv

from research_agent.graph import build_graph
from research_agent.nodes.evidence_store import normalize_url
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


def pretty_print_state(
    result: dict,
    elapsed_seconds: Optional[float] = None,
    embedding_status: Optional[str] = None,
) -> None:
    """Pretty-print the extracted pipeline state to the terminal."""
    difficulty = result.get("difficulty", "N/A")
    route_label = ROUTE_LABELS.get(difficulty, "N/A")
    if difficulty in ("deep", "shallow"):
        branch = "evidence_store"
    elif difficulty == "direct":
        branch = "direct_answer"
    else:
        branch = "N/A"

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
    print("   - Query Understanding: groq (openai/gpt-oss-120b)")
    print("   - Difficulty Router:   nvidia_nim (nvidia/nemotron-3-super-120b-a12b)")
    if result.get("plan"):
        print("   - Planner:             gemini (gemini-3.6-flash)")
    if result.get("answer"):
        print("   - Direct Answer:       groq (openai/gpt-oss-120b)")
    if result.get("ranked_evidence"):
        print("   - Hybrid Retrieval:    local (IndicSBERT + BM25Okapi RRF)")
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
    if difficulty in ("shallow", "deep") and (evidence or evidence_store):
        print("-" * 60)
        print(f" Evidence Store ({len(evidence)} raw -> {len(evidence_store)} unique):")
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
            print(f"   {e_id} [{domain}] {title} ({url})")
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
        for item, e_id in zip(ranked_evidence[:5], resolved_ids[:5]):
            title = item.get("title") or "(No title)"
            url = item.get("source_url") or "(No URL)"
            rrf_score = item.get("rrf_score", 0.0)
            bm25_rank = item.get("bm25_rank", "-")
            semantic_rank = item.get("semantic_rank", "-")
            rank_num = item.get("rank", "-")
            print(
                f"   #{rank_num} [{e_id}] [RRF={rrf_score:.6f} | BM25 rk={bm25_rank} | "
                f"Sem rk={semantic_rank}] {title} ({url})"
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
        print(f"   Claims ({len(claims)}):")
        if claims:
            for claim in claims:
                status = _store_field(claim, "status", "unknown")
                text = _store_field(claim, "claim", "")
                supp = ",".join(_store_field(claim, "supporting_ids", []) or [])
                contra_list = _store_field(claim, "contradicting_ids", []) or []
                if contra_list:
                    contra = ",".join(contra_list)
                    print(f"     [{status}] {text} (supporting: {supp} | contradicting: {contra})")
                else:
                    print(f"     [{status}] {text} (supporting: {supp})")
                note = _store_field(claim, "note", "") or ""
                if str(note).strip():
                    print(f"       note: {str(note).strip()}")
        else:
            print("     (None)")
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
                final_state = compiled_app.invoke(initial_state)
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
                print(
                    f"\nPipeline Error ({query_elapsed:.2f}s): {exc}\n"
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
            pretty_print_state(
                final_state,
                elapsed_seconds=query_elapsed,
                embedding_status=embedding_status,
            )

        return {
            "queries_processed": queries_processed,
            "queries_failed": queries_failed,
            "embedding_load_count": tracker.load_count,
            "embedding_cache_hits": tracker.cache_hit_count,
            "initial_model_load_seconds": tracker.initial_load_seconds,
        }


def _configure_cli_logging() -> None:
    """Configure the package logger at INFO for interactive CLI runs without touching root."""
    pkg_logger = logging.getLogger("research_agent")
    pkg_logger.setLevel(logging.INFO)
    if not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        pkg_logger.addHandler(handler)


def main() -> None:
    """Main CLI entry point."""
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
