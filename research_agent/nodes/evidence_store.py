"""Shared in-memory Evidence Store and path adapters (Stage 6a).

Provides conservative URL normalization, within-batch deduplication, stable
sequential ID assignment, batch-aware ordering, provenance-preserving
verification selection, and the LangGraph ``evidence_store_node``.
"""

from datetime import datetime, timezone
import logging
import re
from typing import Any, Callable, Optional, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from research_agent.evidence_models import EvidenceInput, EvidenceItem
from research_agent.state import ResearchState
from research_agent.url_rules import unwrap_redirect

logger = logging.getLogger(__name__)

_TRACKING_EXACT_PARAMS = frozenset({"fbclid", "gclid", "_gl"})
_CUT_MARK = "[...]"  # between the passages of one search extract
_ID_PATTERN = re.compile(r"^E(\d+)$")


def _default_clock() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _resolve_clock(clock: Optional[Callable[[], str]]) -> Callable[[], str]:
    """Return the injected clock callable or the default UTC ISO clock."""
    return clock if clock is not None else _default_clock


def _is_tracking_param(name: str) -> bool:
    """Return True for tracking query parameters that should be stripped."""
    lowered = name.lower()
    return lowered.startswith("utm_") or lowered in _TRACKING_EXACT_PARAMS


def _merge_unique(existing: list[Any], incoming: Sequence[Any]) -> list[Any]:
    """Append items from ``incoming`` into a copy of ``existing`` without duplicates."""
    merged = list(dict.fromkeys(existing))
    seen = set(merged)
    for value in incoming:
        if value not in seen:
            seen.add(value)
            merged.append(value)
    return merged


def _normalize_url_internal(url: str, *, warn_on_invalid: bool) -> str:
    """Normalize an HTTP/HTTPS URL conservatively, returning '' when invalid."""
    if not isinstance(url, str) or not url.strip():
        if warn_on_invalid:
            logger.warning("Skipping evidence item with empty or non-string URL: %r", url)
        return ""

    raw = unwrap_redirect(url.strip())
    try:
        parts = urlsplit(raw)
    except ValueError as exc:
        if warn_on_invalid:
            logger.warning("Skipping evidence item with unparseable URL %r: %s", url, exc)
        return ""

    scheme = parts.scheme.lower()
    hostname = parts.hostname
    if scheme not in ("http", "https") or not hostname:
        if warn_on_invalid:
            logger.warning("Skipping evidence item with invalid URL %r", url)
        return ""

    lower_host = hostname.lower()
    if ":" in lower_host and not lower_host.startswith("["):
        lower_host = f"[{lower_host}]"

    try:
        port = parts.port
    except ValueError as exc:
        if warn_on_invalid:
            logger.warning("Skipping evidence item with invalid port in URL %r: %s", url, exc)
        return ""

    netloc = f"{lower_host}:{port}" if port is not None else lower_host
    path = parts.path.rstrip("/")

    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking_param(k)
    ]
    query = urlencode(filtered_params, doseq=True)

    # Preserve scheme (http vs https) and leading "www." while dropping fragment.
    return urlunsplit((scheme, netloc, path, query, ""))


def normalize_url(url: str) -> str:
    """Conservatively normalize a URL for deduplication.

    Rules:
    - Replaces known redirect links (such as protect.checkpoint.com) with their target.
    - Lowercases scheme and hostname.
    - Strips tracking parameters (``utm_*``, ``fbclid``, ``gclid``, ``_gl``) while
      preserving meaningful query parameters.
    - Removes ``#fragment`` identifiers.
    - Strips trailing slashes on all paths (so ``https://example.com/`` and
      ``https://example.com`` normalize identically).
    - Does NOT merge ``http``/``https`` and does NOT strip ``www.``.

    Invalid or empty URL policy: returns ``""`` and logs a warning without raising,
    so callers can safely skip invalid items without crashing.
    """
    return _normalize_url_internal(url, warn_on_invalid=True)


def extract_domain(url: str) -> str:
    """Extract the lowercased hostname with a single leading 'www.' removed.

    Note: Uses no public-suffix library, so subdomains such as
    ``news.bbc.co.uk`` and ``bbc.co.uk`` remain distinct domains.
    """
    if not isinstance(url, str) or not url.strip():
        return ""
    try:
        hostname = urlsplit(url.strip()).hostname or ""
    except ValueError:
        return ""
    return hostname.lower().removeprefix("www.")


def _to_evidence_input(item: EvidenceInput | EvidenceItem) -> EvidenceInput:
    """Convert an EvidenceInput or EvidenceItem into an EvidenceInput copy."""
    if isinstance(item, EvidenceInput):
        return item.model_copy(deep=True)
    return EvidenceInput(
        url=item.url,
        title=item.title,
        content=item.content,
        track_ids=list(item.track_ids),
        matched_sub_queries=list(item.matched_sub_queries),
        bm25_score=item.bm25_score,
        semantic_score=item.semantic_score,
        rrf_score=item.rrf_score,
        batch_index=item.batch_index,
        rank=item.rank,
        retrieved_at=item.retrieved_at,
        published_date=item.published_date,
    )


def adapt_shallow_results(
    evidence: Sequence[dict[str, Any]],
    clock: Optional[Callable[[], str]] = None,
) -> list[EvidenceInput]:
    """Convert raw ``shallow_search`` output items into path-agnostic ``EvidenceInput`` items.

    Shallow items carry no retrieval scores, use Tavily's returned order as
    1-indexed ``rank``, have ``batch_index=0``, and leave ``track_ids`` and
    ``matched_sub_queries`` empty.
    """
    clock_fn = _resolve_clock(clock)
    adapted: list[EvidenceInput] = []
    for idx, raw_item in enumerate(evidence, start=1):
        retrieved_at = raw_item.get("retrieved_at") or clock_fn()
        adapted.append(
            EvidenceInput(
                url=raw_item.get("source_url", ""),
                title=raw_item.get("title", "") or "",
                content=raw_item.get("content", "") or "",
                track_ids=[],
                matched_sub_queries=[],
                bm25_score=None,
                semantic_score=None,
                rrf_score=None,
                batch_index=0,
                rank=idx,
                retrieved_at=retrieved_at,
                published_date=raw_item.get("published_date") or "",
            )
        )
    return adapted


def adapt_deep_results(
    ranked_evidence: Sequence[dict[str, Any]],
    raw_evidence: Optional[Sequence[dict[str, Any]]] = None,
    clock: Optional[Callable[[], str]] = None,
) -> list[EvidenceInput]:
    """Convert ``hybrid_retrieval`` ranked items into ``EvidenceInput`` items.

    Because ``hybrid_retrieval`` deduplicates exact URLs and keeps only the first
    occurrence's ``track_id`` and ``sub_query``, this adapter also scans
    ``raw_evidence`` (when provided) to rebuild full ``track_ids`` and
    ``matched_sub_queries`` provenance per normalized URL.
    """
    clock_fn = _resolve_clock(clock)

    raw_tracks_by_norm: dict[str, list[int]] = {}
    raw_queries_by_norm: dict[str, list[str]] = {}
    if raw_evidence:
        for raw_item in raw_evidence:
            norm = _normalize_url_internal(raw_item.get("source_url", ""), warn_on_invalid=False)
            if not norm:
                continue
            track_id = raw_item.get("track_id")
            if track_id is not None:
                raw_tracks_by_norm[norm] = _merge_unique(
                    raw_tracks_by_norm.get(norm, []),
                    [track_id],
                )
            sub_query = raw_item.get("sub_query")
            if sub_query:
                raw_queries_by_norm[norm] = _merge_unique(
                    raw_queries_by_norm.get(norm, []),
                    [sub_query],
                )

    adapted: list[EvidenceInput] = []
    for idx, item in enumerate(ranked_evidence, start=1):
        url = item.get("source_url", "")
        norm = _normalize_url_internal(url, warn_on_invalid=False)

        item_tracks = [item["track_id"]] if item.get("track_id") is not None else []
        item_queries = [item["sub_query"]] if item.get("sub_query") else []

        merged_tracks = _merge_unique(raw_tracks_by_norm.get(norm, []), item_tracks)
        merged_queries = _merge_unique(raw_queries_by_norm.get(norm, []), item_queries)

        retrieved_at = item.get("retrieved_at") or clock_fn()
        adapted.append(
            EvidenceInput(
                url=url,
                title=item.get("title", "") or "",
                content=item.get("content", "") or "",
                track_ids=merged_tracks,
                matched_sub_queries=merged_queries,
                bm25_score=item.get("bm25_score"),
                semantic_score=item.get("semantic_score"),
                rrf_score=item.get("rrf_score"),
                batch_index=0,
                rank=int(item.get("rank", idx)),
                retrieved_at=retrieved_at,
                published_date=item.get("published_date") or "",
            )
        )
    return adapted


def deduplicate_evidence(
    items: Sequence[EvidenceInput | EvidenceItem],
) -> list[EvidenceInput]:
    """Deduplicate items within a single batch by ``normalized_url``.

    Invalid or empty URLs are skipped with a warning. When multiple occurrences
    share a normalized URL within the batch, the better-ranked (lowest ``rank``)
    occurrence's URL, title, content, scores, and rank are kept, while
    ``track_ids`` and ``matched_sub_queries`` are merged without repeats.
    """
    # Known simplification: Tavily snippets can differ per sub-query. Within one
    # batch, the better-ranked occurrence's content wins.
    winners_by_norm: dict[str, EvidenceInput] = {}

    for raw_item in items:
        candidate = _to_evidence_input(raw_item)
        norm = normalize_url(candidate.url)
        if not norm:
            continue

        if norm not in winners_by_norm:
            candidate.track_ids = _merge_unique([], candidate.track_ids)
            candidate.matched_sub_queries = _merge_unique([], candidate.matched_sub_queries)
            winners_by_norm[norm] = candidate
            continue

        existing = winners_by_norm[norm]
        merged_tracks = _merge_unique(existing.track_ids, candidate.track_ids)
        merged_queries = _merge_unique(
            existing.matched_sub_queries,
            candidate.matched_sub_queries,
        )

        if candidate.rank < existing.rank:
            winner = candidate.model_copy(
                update={
                    "track_ids": merged_tracks,
                    "matched_sub_queries": merged_queries,
                }
            )
        else:
            winner = existing.model_copy(
                update={
                    "track_ids": merged_tracks,
                    "matched_sub_queries": merged_queries,
                }
            )
        winners_by_norm[norm] = winner

    return sorted(winners_by_norm.values(), key=lambda item: item.rank)


def _next_id_counter(store: Sequence[EvidenceItem]) -> int:
    """Return the highest numeric suffix among existing 'E<n>' IDs in store."""
    max_id = 0
    for item in store:
        match = _ID_PATTERN.match(item.id)
        if match:
            max_id = max(max_id, int(match.group(1)))
    return max_id


def _with_new_text(new: str, stored: str) -> str:
    """Put the parts of a page's new extract that the stored one lacks in front of it."""
    known = " ".join(stored.split())
    added = [part for part in map(str.strip, new.split(_CUT_MARK)) if part and " ".join(part.split()) not in known]
    return f" {_CUT_MARK} ".join([*added, stored])


def add_evidence(
    store: Sequence[EvidenceItem],
    new_items: Sequence[EvidenceInput | EvidenceItem],
    batch_index: int = 0,
    clock: Optional[Callable[[], str]] = None,
) -> list[EvidenceItem]:
    """Add a batch of evidence items to the store with stable IDs and batch ordering.

    - Deduplicates ``new_items`` within the incoming batch first.
    - Any normalized URL already present in ``store`` keeps its existing item
      and ID; ``track_ids`` and ``matched_sub_queries`` are merged. When a later batch
      returns the page with other text, both texts are kept, the newest first.
    - New unique URLs are stamped with ``batch_index`` and assigned sequential
      IDs after the current maximum (``E1``, ``E2``, ...).
    - Returns the updated store ordered by ``(batch_index, rank)`` ascending.
    """
    clock_fn = _resolve_clock(clock)
    updated_store = [item.model_copy(deep=True) for item in store]
    index_by_norm = {item.normalized_url: idx for idx, item in enumerate(updated_store)}
    next_num = _next_id_counter(updated_store)

    stamped_inputs = [
        _to_evidence_input(item).model_copy(update={"batch_index": batch_index})
        for item in new_items
    ]
    deduped_batch = deduplicate_evidence(stamped_inputs)

    for candidate in deduped_batch:
        norm = _normalize_url_internal(candidate.url, warn_on_invalid=False)
        if not norm:
            continue

        if norm in index_by_norm:
            existing = updated_store[index_by_norm[norm]]
            existing.track_ids = _merge_unique(existing.track_ids, candidate.track_ids)
            existing.matched_sub_queries = _merge_unique(
                existing.matched_sub_queries,
                candidate.matched_sub_queries,
            )
            if batch_index > existing.batch_index:
                existing.content = _with_new_text(candidate.content, existing.content)
            continue

        next_num += 1
        new_record = EvidenceItem(
            id=f"E{next_num}",
            url=candidate.url,
            normalized_url=norm,
            domain=extract_domain(norm),
            title=candidate.title,
            content=candidate.content,
            track_ids=_merge_unique([], candidate.track_ids),
            matched_sub_queries=_merge_unique([], candidate.matched_sub_queries),
            bm25_score=candidate.bm25_score,
            semantic_score=candidate.semantic_score,
            rrf_score=candidate.rrf_score,
            batch_index=batch_index,
            rank=candidate.rank,
            retrieved_at=candidate.retrieved_at or clock_fn(),
            published_date=candidate.published_date,
        )
        index_by_norm[norm] = len(updated_store)
        updated_store.append(new_record)

    return sorted(updated_store, key=lambda item: (item.batch_index, item.rank))


def get_top_k(store: Sequence[EvidenceItem], k: int = 8) -> list[EvidenceItem]:
    """Return up to ``k`` items ordered by ``(batch_index, rank)`` ascending."""
    if k <= 0:
        return []
    ordered = sorted(store, key=lambda item: (item.batch_index, item.rank))
    return ordered[:k]


def get_by_id(store: Sequence[EvidenceItem], evidence_id: str) -> Optional[EvidenceItem]:
    """Return the ``EvidenceItem`` matching ``evidence_id``, or ``None`` if absent."""
    for item in store:
        if item.id == evidence_id:
            return item
    return None


def select_for_verification(
    store: Sequence[EvidenceItem],
    sub_queries: Sequence[str],
    per_sub_query: int = 3,
    max_items: int = 10,
) -> tuple[list[EvidenceItem], list[str]]:
    """Select deep-path evidence per sub-query for Stage 6b cross-verification.

    For each sub-query, selects up to ``per_sub_query`` items whose
    ``matched_sub_queries`` contains that sub-query (ordered by ``(batch_index, rank)``).
    Items with empty ``matched_sub_queries`` are never matched, and sub-queries
    with zero matches are reported in ``uncovered_sub_queries`` with no fallback.

    If the deduplicated union exceeds ``max(max_items, len(sub_queries))``, the
    lowest-ordered non-protected items are dropped while guaranteeing every
    covered sub-query's best item survives.
    """
    ordered_store = sorted(store, key=lambda item: (item.batch_index, item.rank))
    uncovered_sub_queries: list[str] = []
    protected_ids: set[str] = set()
    selected_by_id: dict[str, EvidenceItem] = {}

    for sq in sub_queries:
        matches = [item for item in ordered_store if sq in item.matched_sub_queries]
        if not matches:
            uncovered_sub_queries.append(sq)
            continue

        top_matches = matches[:per_sub_query] if per_sub_query > 0 else []
        if top_matches:
            protected_ids.add(top_matches[0].id)
            for item in top_matches:
                selected_by_id[item.id] = item

    union_ordered = sorted(
        selected_by_id.values(),
        key=lambda item: (item.batch_index, item.rank),
    )
    effective_cap = max(max_items, len(sub_queries))

    if len(union_ordered) <= effective_cap:
        return union_ordered, uncovered_sub_queries

    protected_items = [item for item in union_ordered if item.id in protected_ids]
    non_protected_items = [item for item in union_ordered if item.id not in protected_ids]
    remaining_slots = max(0, effective_cap - len(protected_items))
    kept_ids = {item.id for item in protected_items} | {
        item.id for item in non_protected_items[:remaining_slots]
    }
    trimmed = [item for item in union_ordered if item.id in kept_ids]
    return trimmed, uncovered_sub_queries


def evidence_store_node(
    state: ResearchState,
    clock: Optional[Callable[[], str]] = None,
) -> ResearchState:
    """LangGraph node that populates ``state['evidence_store']`` for shallow or deep paths.

    Selects the input adapter strictly by ``state['difficulty']``:
    - ``'deep'`` -> ``adapt_deep_results(ranked_evidence, raw_evidence=evidence)``
    - ``'shallow'`` -> ``adapt_shallow_results(evidence)``
    """
    difficulty = state.get("difficulty")
    existing_store = state.get("evidence_store", []) or []

    if difficulty == "deep":
        batch_index = int(state.get("iteration_count", 0) or 0)
        adapted = adapt_deep_results(
            state.get("ranked_evidence", []) or [],
            raw_evidence=state.get("evidence", []) or [],
            clock=clock,
        )
    elif difficulty == "shallow":
        batch_index = 0
        adapted = adapt_shallow_results(
            state.get("evidence", []) or [],
            clock=clock,
        )
    else:
        raise ValueError(
            f"Unsupported difficulty '{difficulty}' in evidence_store_node. "
            "Expected 'shallow' or 'deep'."
        )

    updated_store = add_evidence(
        existing_store,
        adapted,
        batch_index=batch_index,
        clock=clock,
    )
    return {
        **state,
        "evidence_store": updated_store,
    }
