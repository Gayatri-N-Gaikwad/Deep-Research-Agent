"""Mocked unit tests for the shared Stage 6a Evidence Store and adapters."""

import logging
from unittest.mock import patch

import pytest

from research_agent.evidence_models import EvidenceInput, EvidenceItem
from research_agent.nodes.evidence_store import (
    adapt_deep_results,
    adapt_shallow_results,
    add_evidence,
    deduplicate_evidence,
    evidence_store_node,
    extract_domain,
    get_by_id,
    get_top_k,
    normalize_url,
    select_for_verification,
)
from research_agent.state import create_initial_state


def _fixed_clock(timestamp: str = "2026-01-15T10:30:00+00:00"):
    return lambda: timestamp


def test_near_identical_urls_collapse_into_one():
    """1. Near-identical URLs (tracking params, fragment, trailing slash) collapse into one."""
    assert normalize_url("https://example.com/") == "https://example.com"
    assert normalize_url("https://example.com") == "https://example.com"

    items = [
        EvidenceInput(
            url="https://Example.COM/article/?utm_source=x&id=42&fbclid=abc#section1",
            title="Article",
            content="Primary content",
            track_ids=[0],
            matched_sub_queries=["q1"],
            rank=1,
            retrieved_at="2026-01-01T00:00:00Z",
        ),
        EvidenceInput(
            url="https://example.com/article?id=42&gclid=xyz&utm_medium=social",
            title="Article duplicate",
            content="Duplicate content",
            track_ids=[1],
            matched_sub_queries=["q2"],
            rank=2,
            retrieved_at="2026-01-01T00:00:00Z",
        ),
        EvidenceInput(
            url="https://example.com/",
            title="Root slash",
            content="Root 1",
            track_ids=[0],
            matched_sub_queries=["q1"],
            rank=3,
            retrieved_at="2026-01-01T00:00:00Z",
        ),
        EvidenceInput(
            url="https://example.com",
            title="Root no slash",
            content="Root 2",
            track_ids=[1],
            matched_sub_queries=["q2"],
            rank=4,
            retrieved_at="2026-01-01T00:00:00Z",
        ),
    ]

    deduped = deduplicate_evidence(items)
    assert len(deduped) == 2
    assert normalize_url(deduped[0].url) == "https://example.com/article?id=42"
    assert normalize_url(deduped[1].url) == "https://example.com"


def test_http_https_and_www_non_www_not_merged():
    """2. http:// vs https:// and www. vs non-www. are NOT merged."""
    urls = [
        "http://example.com/page",
        "https://example.com/page",
        "https://www.example.com/page",
    ]
    items = [
        EvidenceInput(
            url=u,
            title=f"Title {i}",
            content=f"Content {i}",
            rank=i,
            retrieved_at="2026-01-01T00:00:00Z",
        )
        for i, u in enumerate(urls, start=1)
    ]

    deduped = deduplicate_evidence(items)
    assert len(deduped) == 3
    assert [normalize_url(item.url) for item in deduped] == urls


def test_better_ranked_duplicate_content_and_rank_kept():
    """3. The better-ranked duplicate's content, URL, scores, and ranking are kept."""
    worse = EvidenceInput(
        url="https://example.com/report?utm_campaign=a",
        title="Worse title",
        content="Short snippet",
        bm25_score=0.2,
        semantic_score=0.3,
        rrf_score=0.015,
        track_ids=[0],
        matched_sub_queries=["sq1"],
        rank=5,
        retrieved_at="2026-01-01T00:00:00Z",
    )
    better = EvidenceInput(
        url="https://example.com/report#top",
        title="Better title",
        content="Full detailed report content",
        bm25_score=2.5,
        semantic_score=0.92,
        rrf_score=0.032,
        track_ids=[1],
        matched_sub_queries=["sq2"],
        rank=1,
        retrieved_at="2026-01-01T00:00:00Z",
    )

    deduped = deduplicate_evidence([worse, better])
    assert len(deduped) == 1
    winner = deduped[0]
    assert winner.url == "https://example.com/report#top"
    assert winner.title == "Better title"
    assert winner.content == "Full detailed report content"
    assert winner.rank == 1
    assert winner.rrf_score == 0.032


def test_provenance_merged_without_repeats():
    """4. Provenance (track_ids, matched_sub_queries) is merged without repeats."""
    items = [
        EvidenceInput(
            url="https://example.com/shared",
            title="A",
            content="Content A",
            track_ids=[0, 1],
            matched_sub_queries=["q1", "q2"],
            rank=2,
            retrieved_at="2026-01-01T00:00:00Z",
        ),
        EvidenceInput(
            url="https://example.com/shared/?utm_source=x",
            title="B",
            content="Content B",
            track_ids=[1, 2],
            matched_sub_queries=["q2", "q3"],
            rank=1,
            retrieved_at="2026-01-01T00:00:00Z",
        ),
    ]

    deduped = deduplicate_evidence(items)
    assert len(deduped) == 1
    assert deduped[0].track_ids == [0, 1, 2]
    assert deduped[0].matched_sub_queries == ["q1", "q2", "q3"]


def test_ids_unique_and_stable_across_add_evidence():
    """5. IDs are unique, assigned in rank order, and stay stable after subsequent add_evidence."""
    batch0 = [
        EvidenceInput(
            url="https://example.com/second",
            title="Second",
            content="C2",
            rank=2,
            retrieved_at="2026-01-01T00:00:00Z",
        ),
        EvidenceInput(
            url="https://example.com/first",
            title="First",
            content="C1",
            rank=1,
            retrieved_at="2026-01-01T00:00:00Z",
        ),
    ]
    store1 = add_evidence([], batch0, batch_index=0)
    assert [(item.id, item.url) for item in store1] == [
        ("E1", "https://example.com/first"),
        ("E2", "https://example.com/second"),
    ]

    batch1 = [
        EvidenceInput(
            url="https://example.com/third",
            title="Third",
            content="C3",
            rank=1,
            retrieved_at="2026-01-02T00:00:00Z",
        )
    ]
    store2 = add_evidence(store1, batch1, batch_index=1)
    assert [(item.id, item.batch_index, item.url) for item in store2] == [
        ("E1", 0, "https://example.com/first"),
        ("E2", 0, "https://example.com/second"),
        ("E3", 1, "https://example.com/third"),
    ]
    assert len({item.id for item in store2}) == 3


def test_add_evidence_is_idempotent():
    """6. Running add_evidence twice with the same input changes nothing."""
    items = [
        EvidenceInput(
            url="https://example.com/a",
            title="A",
            content="Content A",
            track_ids=[0],
            matched_sub_queries=["sq1"],
            rank=1,
            retrieved_at="2026-01-01T00:00:00Z",
        ),
        EvidenceInput(
            url="https://example.com/b",
            title="B",
            content="Content B",
            track_ids=[1],
            matched_sub_queries=["sq2"],
            rank=2,
            retrieved_at="2026-01-01T00:00:00Z",
        ),
    ]

    once = add_evidence([], items, batch_index=0)
    twice = add_evidence(once, items, batch_index=0)
    assert twice == once


def test_empty_input_and_invalid_urls_handled_safely(caplog):
    """7. Empty input and invalid or empty URLs are skipped with a warning and never crash."""
    assert deduplicate_evidence([]) == []
    assert add_evidence([], [], batch_index=0) == []

    bad_and_good = [
        EvidenceInput(url="", title="Empty", content="x", rank=1, retrieved_at="2026-01-01T00:00:00Z"),
        EvidenceInput(url="   ", title="Spaces", content="x", rank=2, retrieved_at="2026-01-01T00:00:00Z"),
        EvidenceInput(url="not-a-valid-url", title="No scheme", content="x", rank=3, retrieved_at="2026-01-01T00:00:00Z"),
        EvidenceInput(url="ftp://example.com/file", title="FTP", content="x", rank=4, retrieved_at="2026-01-01T00:00:00Z"),
        EvidenceInput(url="https://example.com/valid", title="Valid", content="ok", rank=5, retrieved_at="2026-01-01T00:00:00Z"),
    ]

    with caplog.at_level(logging.WARNING, logger="research_agent.nodes.evidence_store"):
        store = add_evidence([], bad_and_good, batch_index=0)

    assert len(store) == 1
    assert store[0].id == "E1"
    assert store[0].url == "https://example.com/valid"
    assert "Skipping evidence item" in caplog.text


def test_get_top_k_orders_by_batch_index_then_rank_and_shallow_follows_tavily_order():
    """8. get_top_k orders by (batch_index, rank) even when batch 1 has higher rrf_score."""
    batch0 = [
        EvidenceInput(
            url="https://example.com/b0-r2",
            title="Batch 0 Rank 2",
            content="C",
            rrf_score=0.010,
            rank=2,
            retrieved_at="2026-01-01T00:00:00Z",
        ),
        EvidenceInput(
            url="https://example.com/b0-r1",
            title="Batch 0 Rank 1",
            content="C",
            rrf_score=0.012,
            rank=1,
            retrieved_at="2026-01-01T00:00:00Z",
        ),
    ]
    batch1 = [
        EvidenceInput(
            url="https://example.com/b1-r1",
            title="Batch 1 Rank 1",
            content="C",
            rrf_score=0.999,
            rank=1,
            retrieved_at="2026-01-02T00:00:00Z",
        ),
    ]
    store = add_evidence([], batch0, batch_index=0)
    store = add_evidence(store, batch1, batch_index=1)

    top2 = get_top_k(store, k=2)
    assert [item.url for item in top2] == [
        "https://example.com/b0-r1",
        "https://example.com/b0-r2",
    ]
    top3 = get_top_k(store, k=3)
    assert [item.url for item in top3] == [
        "https://example.com/b0-r1",
        "https://example.com/b0-r2",
        "https://example.com/b1-r1",
    ]

    # Shallow path preserves Tavily return order
    shallow_raw = [
        {"sub_query": "q", "source_url": "https://example.com/t1", "title": "T1", "content": "C1", "track_id": 0},
        {"sub_query": "q", "source_url": "https://example.com/t2", "title": "T2", "content": "C2", "track_id": 0},
        {"sub_query": "q", "source_url": "https://example.com/t3", "title": "T3", "content": "C3", "track_id": 0},
    ]
    shallow_store = add_evidence([], adapt_shallow_results(shallow_raw, clock=_fixed_clock()), batch_index=0)
    assert [item.url for item in get_top_k(shallow_store, k=3)] == [
        "https://example.com/t1",
        "https://example.com/t2",
        "https://example.com/t3",
    ]


def test_full_content_preserved_without_truncation():
    """9. Full content is preserved verbatim in the Evidence Store."""
    long_content = "Paragraph " + ("X" * 15000) + " END_MARKER"
    store = add_evidence(
        [],
        [
            EvidenceInput(
                url="https://example.com/long",
                title="Long Doc",
                content=long_content,
                rank=1,
                retrieved_at="2026-01-01T00:00:00Z",
            )
        ],
    )
    assert len(store[0].content) == len(long_content)
    assert store[0].content == long_content
    assert get_by_id(store, "E1") == store[0]
    assert get_by_id(store, "E999") is None


def test_select_for_verification_low_global_rank_represented_and_best_survives_trimming():
    """10. Low-global-rank sub-query evidence is represented; cap respected; best item per sq survives."""
    items = []
    # sq1 gets ranks 1..5
    for r in range(1, 6):
        items.append(
            EvidenceInput(
                url=f"https://example.com/sq1-{r}",
                title=f"SQ1 {r}",
                content=f"C {r}",
                track_ids=[0],
                matched_sub_queries=["sq1"],
                rank=r,
                retrieved_at="2026-01-01T00:00:00Z",
            )
        )
    # sq2 gets ranks 6..10 (globally low)
    for r in range(6, 11):
        items.append(
            EvidenceInput(
                url=f"https://example.com/sq2-{r}",
                title=f"SQ2 {r}",
                content=f"C {r}",
                track_ids=[1],
                matched_sub_queries=["sq2"],
                rank=r,
                retrieved_at="2026-01-01T00:00:00Z",
            )
        )

    store = add_evidence([], items, batch_index=0)
    selected, uncovered = select_for_verification(
        store,
        sub_queries=["sq1", "sq2"],
        per_sub_query=3,
        max_items=4,
    )

    assert uncovered == []
    assert len(selected) == 4
    selected_ranks = [item.rank for item in selected]
    assert 1 in selected_ranks  # best of sq1
    assert 6 in selected_ranks  # best of sq2 (survives trimming despite global rank 6)
    assert selected_ranks == [1, 2, 3, 6]


def test_select_for_verification_uncovered_sub_query_no_fallback():
    """11. Uncovered sub-query yields no items, appears in uncovered_sub_queries, never falls back."""
    store = add_evidence(
        [],
        [
            EvidenceInput(
                url="https://example.com/sq1",
                title="SQ1",
                content="Content",
                track_ids=[0],
                matched_sub_queries=["sq1"],
                rank=1,
                retrieved_at="2026-01-01T00:00:00Z",
            ),
            EvidenceInput(
                url="https://example.com/shallow-like",
                title="Shallow",
                content="No sub-queries",
                track_ids=[],
                matched_sub_queries=[],
                rank=2,
                retrieved_at="2026-01-01T00:00:00Z",
            ),
        ],
        batch_index=0,
    )

    selected, uncovered = select_for_verification(store, ["sq1", "sq_missing"], per_sub_query=3, max_items=10)
    assert [item.id for item in selected] == ["E1"]
    assert uncovered == ["sq_missing"]

    selected_none, uncovered_all = select_for_verification(store, ["sq_missing_1", "sq_missing_2"])
    assert selected_none == []
    assert uncovered_all == ["sq_missing_1", "sq_missing_2"]


def test_later_batch_duplicate_keeps_existing_item_id_and_merges_provenance():
    """12. Duplicate in a later batch keeps existing item & ID, merges provenance, assigns no new ID."""
    batch0 = [
        EvidenceInput(
            url="https://example.com/shared",
            title="Original Title",
            content="Original Content",
            track_ids=[0],
            matched_sub_queries=["sq1"],
            rank=1,
            retrieved_at="2026-01-01T00:00:00Z",
        )
    ]
    store = add_evidence([], batch0, batch_index=0)

    batch1 = [
        EvidenceInput(
            url="https://example.com/shared/?utm_source=refinement#top",
            title="Newer Title",
            content="Newer Content",
            track_ids=[2],
            matched_sub_queries=["sq3"],
            rank=1,
            retrieved_at="2026-01-02T00:00:00Z",
        ),
        EvidenceInput(
            url="https://example.com/brand-new",
            title="Brand New",
            content="New Content",
            track_ids=[2],
            matched_sub_queries=["sq3"],
            rank=2,
            retrieved_at="2026-01-02T00:00:00Z",
        ),
    ]
    updated = add_evidence(store, batch1, batch_index=1)

    assert len(updated) == 2
    assert updated[0].id == "E1"
    assert updated[0].title == "Original Title"
    assert updated[0].content == "Newer Content [...] Original Content"
    assert updated[0].batch_index == 0
    assert updated[0].track_ids == [0, 2]
    assert updated[0].matched_sub_queries == ["sq1", "sq3"]
    assert updated[1].id == "E2"
    assert updated[1].batch_index == 1


def test_shallow_and_deep_samples_convert_through_same_store():
    """13. Both shallow-shaped and deep-shaped samples convert to EvidenceItem through the same store."""
    fixed = _fixed_clock("2026-02-01T12:00:00+00:00")

    shallow_state = {
        **create_initial_state("capital of France"),
        "difficulty": "shallow",
        "evidence": [
            {
                "sub_query": "capital of France",
                "source_url": "https://www.britannica.com/place/Paris",
                "title": "Paris",
                "content": "Paris is the capital of France.",
                "track_id": 0,
            }
        ],
    }
    shallow_out = evidence_store_node(shallow_state, clock=fixed)
    assert len(shallow_out["evidence_store"]) == 1
    s_item = shallow_out["evidence_store"][0]
    assert isinstance(s_item, EvidenceItem)
    assert s_item.id == "E1"
    assert s_item.track_ids == []
    assert s_item.matched_sub_queries == []
    assert s_item.bm25_score is None
    assert s_item.semantic_score is None
    assert s_item.rrf_score is None
    assert s_item.rank == 1
    assert s_item.domain == "britannica.com"

    deep_state = {
        **create_initial_state("Compare US and Japan"),
        "difficulty": "deep",
        "evidence": [
            {
                "sub_query": "US policy",
                "source_url": "https://example.org/us",
                "title": "US Policy",
                "content": "US fiscal details.",
                "track_id": 0,
            }
        ],
        "ranked_evidence": [
            {
                "sub_query": "US policy",
                "source_url": "https://example.org/us",
                "title": "US Policy",
                "content": "US fiscal details.",
                "track_id": 0,
                "bm25_score": 1.5,
                "bm25_rank": 1,
                "semantic_score": 0.88,
                "semantic_rank": 1,
                "rrf_score": 0.03278689,
                "rank": 1,
            }
        ],
    }
    deep_out = evidence_store_node(deep_state, clock=fixed)
    assert len(deep_out["evidence_store"]) == 1
    d_item = deep_out["evidence_store"][0]
    assert isinstance(d_item, EvidenceItem)
    assert d_item.id == "E1"
    assert d_item.track_ids == [0]
    assert d_item.matched_sub_queries == ["US policy"]
    assert d_item.rrf_score == 0.03278689
    assert d_item.rank == 1


def test_retrieved_at_deterministic_with_injected_clock():
    """14. retrieved_at is deterministic with an injected clock."""
    fixed_ts = "2026-03-10T08:00:00+00:00"
    adapted = adapt_shallow_results(
        [{"sub_query": "q", "source_url": "https://example.com/1", "title": "T", "content": "C", "track_id": 0}],
        clock=_fixed_clock(fixed_ts),
    )
    store = add_evidence([], adapted, clock=_fixed_clock(fixed_ts))
    assert store[0].retrieved_at == fixed_ts


def test_domain_extraction_strips_leading_www_only():
    """15. domain is the lowercased hostname without a leading 'www.'."""
    assert extract_domain("https://WWW.Example.COM/path") == "example.com"
    assert extract_domain("https://news.bbc.co.uk/world") == "news.bbc.co.uk"
    assert extract_domain("https://bbc.co.uk/news") == "bbc.co.uk"
    assert extract_domain("https://www.news.bbc.co.uk/world") == "news.bbc.co.uk"


def test_select_for_verification_more_sub_queries_than_max_items():
    """16. When len(sub_queries) > max_items, every covered sub-query's best item still returns."""
    sub_queries = [f"sq{i}" for i in range(5)]
    items = [
        EvidenceInput(
            url=f"https://example.com/{i}",
            title=f"Doc {i}",
            content=f"Content {i}",
            track_ids=[i],
            matched_sub_queries=[f"sq{i}"],
            rank=i + 1,
            retrieved_at="2026-01-01T00:00:00Z",
        )
        for i in range(5)
    ]
    store = add_evidence([], items, batch_index=0)

    selected, uncovered = select_for_verification(store, sub_queries, per_sub_query=2, max_items=2)
    assert uncovered == []
    assert len(selected) == 5
    assert [item.id for item in selected] == ["E1", "E2", "E3", "E4", "E5"]


def test_deep_provenance_recovery_across_two_tracks():
    """17. A URL returned by two tracks in raw evidence gets both track_ids and both sub-queries."""
    raw_evidence = [
        {
            "sub_query": "US monetary policy",
            "source_url": "https://imf.org/report?utm_source=track0",
            "title": "IMF Report",
            "content": "Track 0 snippet",
            "track_id": 0,
        },
        {
            "sub_query": "Japan monetary policy",
            "source_url": "https://imf.org/report#summary",
            "title": "IMF Report",
            "content": "Track 1 snippet",
            "track_id": 1,
        },
        {
            "sub_query": "US monetary policy",
            "source_url": "https://fed.gov/notes",
            "title": "Fed Notes",
            "content": "Fed snippet",
            "track_id": 0,
        },
        {
            "sub_query": "Japan monetary policy",
            "source_url": "https://fed.gov/notes",  # exact duplicate dropped by hybrid_retrieval
            "title": "Fed Notes",
            "content": "Fed snippet",
            "track_id": 1,
        },
    ]
    # Simulate hybrid_retrieval keeping only the first occurrence for exact duplicate https://fed.gov/notes
    ranked_evidence = [
        {
            "sub_query": "US monetary policy",
            "source_url": "https://fed.gov/notes",
            "title": "Fed Notes",
            "content": "Fed snippet",
            "track_id": 0,
            "bm25_score": 2.0,
            "bm25_rank": 1,
            "semantic_score": 0.9,
            "semantic_rank": 1,
            "rrf_score": 0.03278689,
            "rank": 1,
        },
        {
            "sub_query": "US monetary policy",
            "source_url": "https://imf.org/report?utm_source=track0",
            "title": "IMF Report",
            "content": "Track 0 snippet",
            "track_id": 0,
            "bm25_score": 1.5,
            "bm25_rank": 2,
            "semantic_score": 0.85,
            "semantic_rank": 2,
            "rrf_score": 0.03225806,
            "rank": 2,
        },
    ]

    adapted = adapt_deep_results(
        ranked_evidence,
        raw_evidence=raw_evidence,
        clock=_fixed_clock(),
    )
    store = add_evidence([], adapted, batch_index=0)

    assert len(store) == 2
    fed = get_by_id(store, "E1")
    imf = get_by_id(store, "E2")
    assert fed is not None and imf is not None
    assert fed.track_ids == [0, 1]
    assert fed.matched_sub_queries == ["US monetary policy", "Japan monetary policy"]
    assert imf.track_ids == [0, 1]
    assert imf.matched_sub_queries == ["US monetary policy", "Japan monetary policy"]


def test_deep_with_empty_ranked_evidence_produces_empty_store_without_shallow_adapter():
    """18. Deep path with empty ranked_evidence produces empty evidence_store and never calls adapt_shallow_results."""
    state = {
        **create_initial_state("Compare US and Japan"),
        "difficulty": "deep",
        "evidence": [
            {
                "sub_query": "US",
                "source_url": "https://example.com/raw",
                "title": "Raw",
                "content": "Raw content",
                "track_id": 0,
            }
        ],
        "ranked_evidence": [],
    }

    with patch("research_agent.nodes.evidence_store.adapt_shallow_results") as mock_shallow:
        out = evidence_store_node(state, clock=_fixed_clock())

    mock_shallow.assert_not_called()
    assert out["evidence_store"] == []
