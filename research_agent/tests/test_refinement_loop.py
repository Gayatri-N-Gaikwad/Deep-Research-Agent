"""Mocked offline unit & end-to-end loop tests for Stage 7 (Tasks E.1 - E.5)."""

from unittest.mock import MagicMock, patch

import pytest

from research_agent import refinement_config
from research_agent.evidence_models import Claim, EvidenceInput, EvidenceItem, VerificationReport
from research_agent.graph import build_graph, get_graph_invoke_config
from research_agent.nodes.cross_verification import (
    CrossVerificationError,
    cross_verification,
)
from research_agent.nodes.difficulty_router import DifficultyClassification
from research_agent.nodes.direct_answer import DirectAnswer
from research_agent.nodes.evidence_store import add_evidence
from research_agent.nodes.planner import ResearchPlan
from research_agent.nodes.query_understanding import QueryAnalysis
from research_agent.nodes.refinement_search import (
    _rank_new_batch_with_diagnostics,
    merge_new_evidence,
    rank_new_batch,
    refinement_search,
    run_refinement_searches,
    snapshot_claims,
    tag_target_sub_query,
)
from research_agent.nodes.refinement_verification import (
    refinement_verification,
    select_for_reverification,
    select_for_reverification_with_diagnostics,
)
from research_agent.refinement_models import RefinementPlan, RefinementQuery, RefinementRecord
from research_agent.state import ResearchState, create_initial_state


def _make_store_item(
    eid: str,
    domain: str,
    sub_queries: list[str],
    *,
    batch_index: int = 0,
    rank: int = 1,
    content: str = "Full source text content",
    path: str | None = None,
) -> EvidenceItem:
    slug = path or eid.lower()
    url = f"https://{domain}/{slug}"
    return EvidenceItem(
        id=eid,
        url=url,
        normalized_url=url,
        domain=domain,
        title=f"Title {eid}",
        content=content,
        track_ids=[0],
        matched_sub_queries=sub_queries,
        batch_index=batch_index,
        rank=rank,
        retrieved_at="2026-01-01T00:00:00Z",
    )


class _SequenceLLM:
    def __init__(self, responses: list[object]):
        self._responses = list(responses)
        self.calls: list[object] = []

    def with_structured_output(self, _schema):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        if not self._responses:
            raise AssertionError("Unexpected extra LLM call")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class _MockEmbeddingModel:
    def encode(self, texts, show_progress_bar: bool = False):
        if isinstance(texts, str):
            return [1.0, 0.0, 0.0]
        return [[1.0, 0.1 * i, 0.0] for i, _ in enumerate(texts)]


class _ScriptedTavily:
    """Mock Tavily client dispatching per query or raising configured failures."""

    def __init__(self, responses: dict[str, list[dict] | Exception]):
        self._responses = responses
        self.queries_seen: list[str] = []

    def search(self, query: str, max_results: int = 5):
        self.queries_seen.append(query)
        val = self._responses.get(query, [])
        if isinstance(val, Exception):
            raise val
        return {"results": val}


# ------------------------------------------------------------------------------
# E.1 cross_verification selected_items tests
# ------------------------------------------------------------------------------


def test_cross_verification_omitted_selected_items_unchanged_and_supplied_skips_selection():
    """1. Default behavior unchanged when omitted; supplying selected_items skips select_for_verification."""
    sub_queries = ["sq1", "sq2"]
    store = [
        _make_store_item("E1", "a.com", ["sq1"], rank=1),
        _make_store_item("E2", "b.com", ["sq1"], rank=2),
        _make_store_item("E3", "c.com", ["sq2"], rank=3),
    ]
    report = VerificationReport(
        claims=[
            Claim(claim="C1", sub_query="sq1", supporting_ids=["E1", "E2"], contradicting_ids=[], status="consistent", note=""),
            Claim(claim="C2", sub_query="sq2", supporting_ids=["E3"], contradicting_ids=[], status="single_source", note=""),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="Summary.",
    )

    state = {
        **create_initial_state("Q"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }
    out_default = cross_verification(state, llm=_SequenceLLM([report]))
    assert out_default["verification_report"].claims[0].status == "consistent"
    assert out_default["verification_report"].uncovered_sub_queries == []

    with patch("research_agent.nodes.cross_verification.select_for_verification") as mock_select:
        out_supplied = cross_verification(
            state,
            llm=_SequenceLLM([report]),
            selected_items=store,
        )
    mock_select.assert_not_called()
    assert out_supplied["verification_report"].claims == out_default["verification_report"].claims


def test_cross_verification_supplied_items_flags_every_sub_query_without_a_claim():
    """2. Evidence in the store does not cover a sub-query; only a valid claim does."""
    sub_queries = ["sq1", "sq2", "sq3"]
    store = [
        _make_store_item("E1", "a.com", ["sq1"], rank=1),
        _make_store_item("E2", "b.com", ["sq2"], rank=2),  # in store, NOT in selected_items
    ]
    llm_report = VerificationReport(
        claims=[
            Claim(claim="C1", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=[], status="single_source", note=""),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="Summary.",
    )
    state = {
        **create_initial_state("Q"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }
    out = cross_verification(state, llm=_SequenceLLM([llm_report]), selected_items=[store[0]])
    assert out["verification_report"].uncovered_sub_queries == ["sq2", "sq3"]


def test_cross_verification_supplied_items_rejects_unselected_store_id_and_accepts_supplied():
    """3. Cited ID in store but absent from selected_items is rejected; supplied ID is accepted."""
    sub_queries = ["sq1"]
    e1 = _make_store_item("E1", "a.com", ["sq1"], rank=1)
    e2 = _make_store_item("E2", "b.com", ["sq1"], rank=2)
    store = [e1, e2]
    bad_report = VerificationReport(
        claims=[
            Claim(claim="C1", sub_query="sq1", supporting_ids=["E2"], contradicting_ids=[], status="single_source", note=""),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s",
    )
    state = {
        **create_initial_state("Q"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }
    with pytest.raises(CrossVerificationError, match="E2"):
        cross_verification(state, llm=_SequenceLLM([bad_report, bad_report]), selected_items=[e1])

    good_report = VerificationReport(
        claims=[
            Claim(claim="C1", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=[], status="single_source", note=""),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="s",
    )
    out = cross_verification(state, llm=_SequenceLLM([good_report]), selected_items=[e1])
    assert out["verification_report"].claims[0].supporting_ids == ["E1"]


# ------------------------------------------------------------------------------
# E.2 refinement_search tests
# ------------------------------------------------------------------------------


def test_new_ids_after_max_old_untouched_and_idempotent_merge():
    """4. New items get E3/E4 after E1/E2; old IDs stay stable; re-adding is idempotent."""
    store = [
        _make_store_item("E1", "a.com", ["sq1"], rank=1),
        _make_store_item("E2", "b.com", ["sq1"], rank=2),
    ]
    new_inputs = [
        EvidenceInput(
            url="https://c.com/new1",
            title="New 1",
            content="Body 1",
            track_ids=[100],
            matched_sub_queries=["rq1", "sq1"],
            rank=1,
            retrieved_at="2026-01-02T00:00:00Z",
        ),
        EvidenceInput(
            url="https://d.com/new2",
            title="New 2",
            content="Body 2",
            track_ids=[100],
            matched_sub_queries=["rq1", "sq1"],
            rank=2,
            retrieved_at="2026-01-02T00:00:00Z",
        ),
    ]
    merged_once = merge_new_evidence(store, new_inputs, batch_index=1)
    assert [(it.id, it.batch_index) for it in merged_once] == [
        ("E1", 0),
        ("E2", 0),
        ("E3", 1),
        ("E4", 1),
    ]
    merged_twice = merge_new_evidence(merged_once, new_inputs, batch_index=1)
    assert merged_twice == merged_once


def test_tagging_track_ids_across_rounds_batch_index_and_ranked_evidence_untouched():
    """5. New items carry refinement query + target_sub_query, track_ids 100+/200+, batch_index=iter+1, ranked_evidence untouched."""
    plan = [
        RefinementQuery(
            query="refinement query zero",
            trigger="uncovered",
            target="sq2",
            target_sub_query="sq2",
            strategy="reformulate",
            rationale="Fill gap.",
        ),
        RefinementQuery(
            query="refinement query one",
            trigger="single_source",
            target="claim",
            target_sub_query="sq1",
            strategy="find_corroboration",
            rationale="Corroborate.",
        ),
    ]
    tavily = _ScriptedTavily({
        "refinement query zero": [{"url": "https://x.org/0", "title": "X0", "content": "Content X0"}],
        "refinement query one": [{"url": "https://y.org/1", "title": "Y1", "content": "Content Y1"}],
    })
    first_pass_ranked = [{"sub_query": "sq1", "source_url": "https://a.com/e1", "title": "T", "content": "C", "track_id": 0, "bm25_score": 1.0, "bm25_rank": 1, "semantic_score": 0.9, "semantic_rank": 1, "rrf_score": 0.03, "rank": 1}]

    state = {
        **create_initial_state("Original query"),
        "difficulty": "deep",
        "sub_queries": ["sq1", "sq2"],
        "ranked_evidence": first_pass_ranked,
        "evidence_store": [_make_store_item("E1", "a.com", ["sq1"], rank=1)],
        "verification_report": VerificationReport(claims=[], conflicts=[], uncovered_sub_queries=["sq2"], overall_reliability="low", summary="s"),
        "refinement_plan": plan,
        "iteration_count": 0,
    }
    out0 = refinement_search(state, client=tavily, embedding_model=_MockEmbeddingModel())
    assert out0["stop_reason"] is None
    assert out0["ranked_evidence"] == first_pass_ranked
    added = [it for it in out0["evidence_store"] if it.batch_index == 1]
    assert len(added) == 2
    assert added[0].track_ids == [100]
    assert added[0].matched_sub_queries == ["refinement query zero", "sq2"]
    assert added[1].track_ids == [101]
    assert added[1].matched_sub_queries == ["refinement query one", "sq1"]

    # Round 2 (iteration_count == 1) uses track_ids 200+ and batch_index=2
    raw_round2 = run_refinement_searches(
        [plan[0]],
        iteration_count=1,
        client=_ScriptedTavily({"refinement query zero": [{"url": "https://z.org/2", "title": "Z", "content": "C"}]}),
    )
    assert raw_round2[0]["track_id"] == 200


def test_rank_new_batch_interleaves_per_query_ranks():
    """rank_new_batch scores each query against its own text and interleaves ranks across queries."""
    plan = [
        RefinementQuery(query="alpha", trigger="uncovered", target="sq1", target_sub_query="sq1", strategy="reformulate", rationale="r"),
        RefinementQuery(query="beta", trigger="uncovered", target="sq2", target_sub_query="sq2", strategy="reformulate", rationale="r"),
    ]
    raw = [
        {"sub_query": "alpha", "source_url": "https://a.com/1", "title": "alpha", "content": "alpha doc 1", "track_id": 100},
        {"sub_query": "alpha", "source_url": "https://a.com/2", "title": "other", "content": "unrelated", "track_id": 100},
        {"sub_query": "beta", "source_url": "https://b.com/1", "title": "beta", "content": "beta doc 1", "track_id": 101},
        {"sub_query": "beta", "source_url": "https://b.com/2", "title": "other", "content": "unrelated", "track_id": 101},
    ]
    ranked = rank_new_batch(raw, plan, embedding_model=_MockEmbeddingModel())
    assert [r["sub_query"] for r in ranked] == ["alpha", "beta", "alpha", "beta"]
    assert [r["rank"] for r in ranked] == [1, 2, 3, 4]


def test_rank_new_batch_filters_semantic_scores_and_applies_per_query_cap():
    """Scores below 0.40 are dropped, then only the top three per query are kept."""
    plan = [
        RefinementQuery(query=name, trigger="uncovered", target=f"sq{idx}", target_sub_query=f"sq{idx}", strategy="reformulate", rationale="r")
        for idx, name in enumerate(("alpha", "beta"), start=1)
    ]
    assert refinement_config.REFINEMENT_MIN_SEMANTIC_SCORE == 0.40
    assert refinement_config.REFINEMENT_TOP_N_PER_QUERY == 3
    raw = [
        {"sub_query": query, "source_url": f"https://{query}.com/{i}", "title": str(i), "content": "doc", "track_id": 100 + idx}
        for idx, query in enumerate(("alpha", "beta"))
        for i in range(5)
    ]
    def scored_for_query(state, **_kwargs):
        query = state["raw_query"]
        query_items = [item for item in raw if item["sub_query"] == query]
        return {"ranked_evidence": [
            {**item, "semantic_score": score, "semantic_rank": rank, "bm25_score": 1.0, "bm25_rank": rank, "rrf_score": 0.1, "rank": rank}
            for rank, (item, score) in enumerate(zip(query_items, [0.39, 0.40, 0.41, 0.50, 0.60]), start=1)
        ]}
    with patch("research_agent.nodes.refinement_search.hybrid_retrieval", side_effect=scored_for_query):
        kept, diagnostics = _rank_new_batch_with_diagnostics(raw, plan)
    assert len(kept) == 6
    assert [item["semantic_score"] for item in kept] == [0.60, 0.60, 0.50, 0.50, 0.41, 0.41]
    assert [(item["semantic_score"], item["disposition"]) for item in diagnostics if item["disposition"] != "kept"] == [
        (0.39, "below_semantic_threshold"),
        (0.40, "over_per_query_cap"),
        (0.39, "below_semantic_threshold"),
        (0.40, "over_per_query_cap"),
    ]


def test_rank_new_batch_single_item_skips_threshold_and_keeps_score_one():
    """A one-result per-query batch with semantic_score 1.0 bypasses the threshold and remains capped."""
    plan = [RefinementQuery(query="alpha", trigger="uncovered", target="sq1", target_sub_query="sq1", strategy="reformulate", rationale="r")]
    raw = [{"sub_query": "alpha", "source_url": "https://a.com/1", "title": "A", "content": "doc", "track_id": 100}]
    scored = [{**raw[0], "semantic_score": 1.0, "semantic_rank": 1, "bm25_score": 1.0, "bm25_rank": 1, "rrf_score": 0.1, "rank": 1}]
    with patch("research_agent.nodes.refinement_search.hybrid_retrieval", return_value={"ranked_evidence": scored}):
        kept, diagnostics = _rank_new_batch_with_diagnostics(raw, plan)
    assert len(kept) == 1
    assert kept[0]["semantic_score"] == 1.0
    assert diagnostics[0]["disposition"] == "kept"


def test_all_filtered_refinement_stops_no_new_evidence_and_records_scores(caplog):
    """A fully filtered batch stops explicitly and records each dropped semantic score."""
    plan = [RefinementQuery(query="rq1", trigger="uncovered", target="sq1", target_sub_query="sq1", strategy="reformulate", rationale="r")]
    raw = [
        {"sub_query": "rq1", "source_url": "https://a.com/1", "title": "Off topic 1", "content": "doc", "track_id": 100},
        {"sub_query": "rq1", "source_url": "https://a.com/2", "title": "Off topic 2", "content": "doc", "track_id": 100},
    ]
    scored = [
        {**item, "semantic_score": 0.2, "semantic_rank": rank, "bm25_score": 1.0, "bm25_rank": rank, "rrf_score": 0.1, "rank": rank}
        for rank, item in enumerate(raw, start=1)
    ]
    state = {
        **create_initial_state("Q"),
        "difficulty": "deep",
        "sub_queries": ["sq1"],
        "verification_report": VerificationReport(claims=[], conflicts=[], uncovered_sub_queries=["sq1"], overall_reliability="low", summary="gap"),
        "refinement_plan": plan,
    }
    with patch("research_agent.nodes.refinement_search.run_refinement_searches", return_value=raw), \
         patch("research_agent.nodes.refinement_search.hybrid_retrieval", return_value={"ranked_evidence": scored}), \
         caplog.at_level("INFO", logger="research_agent.nodes.refinement_search"):
        out = refinement_search(state)
    assert out["stop_reason"] == "no_new_evidence"
    assert "all_filtered=True" in caplog.text
    record = out["refinement_history"][-1]
    assert record.kept_items == []
    assert [item["semantic_score"] for item in record.dropped_items] == [0.2, 0.2]


def test_known_url_merges_provenance_and_tag_only_change_detected():
    """6 & 7a. Existing URL gains target_sub_query tag without duplicate item; counted in last_changed_count & last_new_evidence_ids."""
    existing = _make_store_item("E1", "reuters.com", ["sq1"], rank=1, path="shared")
    plan = [
        RefinementQuery(
            query="find sq2 coverage",
            trigger="uncovered",
            target="sq2",
            target_sub_query="sq2",
            strategy="reformulate",
            rationale="Find sq2.",
        )
    ]
    tavily = _ScriptedTavily({
        "find sq2 coverage": [{"url": "https://reuters.com/shared", "title": "Shared", "content": "Same URL"}]
    })
    state = {
        **create_initial_state("Q"),
        "difficulty": "deep",
        "sub_queries": ["sq1", "sq2"],
        "evidence_store": [existing],
        "verification_report": VerificationReport(claims=[], conflicts=[], uncovered_sub_queries=["sq2"], overall_reliability="low", summary="s"),
        "refinement_plan": plan,
        "iteration_count": 0,
    }
    out = refinement_search(state, client=tavily, embedding_model=_MockEmbeddingModel())
    assert out["stop_reason"] is None
    assert len(out["evidence_store"]) == 1
    assert out["evidence_store"][0].id == "E1"
    assert out["evidence_store"][0].matched_sub_queries == ["sq1", "find sq2 coverage", "sq2"]
    assert out["last_changed_count"] == 1
    assert out["last_new_evidence_ids"] == {"find sq2 coverage": ["E1"]}


def test_zero_change_shortcut_stops_no_new_evidence_without_verification_call():
    """7b. No new IDs, no new target tags and no new text -> last_changed_count == 0, STOP no_new_evidence, no verification call."""
    existing = _make_store_item("E1", "reuters.com", ["sq1"], rank=1, path="same")
    plan = [
        RefinementQuery(
            query="corroborate sq1",
            trigger="single_source",
            target="c1",
            target_sub_query="sq1",
            strategy="find_corroboration",
            rationale="Find 2nd source.",
        )
    ]
    tavily = _ScriptedTavily({
        "corroborate sq1": [{"url": "https://reuters.com/same", "title": "Same", "content": existing.content}]
    })
    state = {
        **create_initial_state("Q"),
        "difficulty": "deep",
        "sub_queries": ["sq1"],
        "evidence_store": [existing],
        "verification_report": VerificationReport(
            claims=[Claim(claim="c1", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=[], status="single_source", note="1 domain")],
            conflicts=[],
            uncovered_sub_queries=[],
            overall_reliability="medium",
            summary="s",
        ),
        "refinement_plan": plan,
        "trigger_fingerprints": ["single_source:sq1"],
        "iteration_count": 0,
    }
    with patch("research_agent.nodes.refinement_verification.cross_verification") as mock_cv:
        app_out = refinement_search(state, client=tavily, embedding_model=_MockEmbeddingModel())
    mock_cv.assert_not_called()
    assert app_out["stop_reason"] == "no_new_evidence"
    assert app_out["last_changed_count"] == 0
    assert app_out["iteration_count"] == 1
    assert len(app_out["refinement_history"]) == 1
    assert app_out["refinement_history"][0].stop_reason == "no_new_evidence"
    assert len(app_out["unresolved_issues"]) == 1


# ------------------------------------------------------------------------------
# E.3 select_for_reverification tests
# ------------------------------------------------------------------------------


def test_select_for_reverification_solves_squeeze_out_and_pins_and_hard_max():
    """8 & 9. Sub-query with >=3 first-round items still passes new items; forced pins expand cap up to REVERIFY_HARD_MAX and drop order is enforced."""
    sub_queries = ["sq1", "sq2"]
    # sq1 already has 4 items in batch 0 (E1..E4); E5 is new refinement item at batch 1
    store = [
        _make_store_item("E1", "d1.com", ["sq1"], batch_index=0, rank=1),
        _make_store_item("E2", "d2.com", ["sq1"], batch_index=0, rank=2),
        _make_store_item("E3", "d3.com", ["sq1"], batch_index=0, rank=3),
        _make_store_item("E4", "d4.com", ["sq1"], batch_index=0, rank=4),
        _make_store_item("E5", "d5.com", ["sq2"], batch_index=0, rank=5),
        _make_store_item("E6", "new1.com", ["sq1"], batch_index=1, rank=1),
    ]
    prev_report = VerificationReport(
        claims=[
            Claim(claim="Contested", sub_query="sq1", supporting_ids=["E4"], contradicting_ids=[], status="single_source", note=""),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="s",
    )
    selected = select_for_reverification(
        store,
        sub_queries,
        prev_report,
        {"rq1": ["E6"]},
    )
    selected_ids = [it.id for it in selected]
    # E6 (batch 1) reaches verifier despite E1..E3 filling sq1; E4 (pinned_old) also kept
    assert "E6" in selected_ids
    assert "E4" in selected_ids
    assert selected_ids == ["E1", "E2", "E3", "E4", "E5", "E6"]

    # Hard max test: non-forced dropped first, then pinned_old-only, then pinned_new last
    big_store = [
        _make_store_item(f"E{i}", f"d{i}.com", ["sq1"], batch_index=0, rank=i)
        for i in range(1, 7)
    ] + [
        _make_store_item("E7", "new1.com", ["sq1"], batch_index=1, rank=1),
        _make_store_item("E8", "new2.com", ["sq1"], batch_index=1, rank=2),
    ]
    report_pin = VerificationReport(
        claims=[
            Claim(claim="Pinned old", sub_query="sq1", supporting_ids=["E5"], contradicting_ids=["E6"], status="contradicted", note=""),
        ],
        conflicts=["c"],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s",
    )
    # base_selected returns E1, E2, E3 (non-forced); pinned_old={E5, E6}; pinned_new={E7, E8}. Total=7, hard_max=5 -> drop 2 non-forced (E3, E2)
    trimmed = select_for_reverification(
        big_store,
        ["sq1"],
        report_pin,
        {"rq": ["E7", "E8"]},
        base_max_items=3,
        new_per_query=2,
        hard_max=5,
    )
    assert [it.id for it in trimmed] == ["E1", "E5", "E6", "E7", "E8"]

    # Exceed even with forced only (hard_max=3): pinned_old-only E6, E5 drop before pinned_new E7, E8
    trimmed_tight = select_for_reverification(
        big_store,
        ["sq1"],
        report_pin,
        {"rq": ["E7", "E8"]},
        base_max_items=3,
        new_per_query=2,
        hard_max=3,
    )
    assert "E7" in [it.id for it in trimmed_tight]
    assert "E8" in [it.id for it in trimmed_tight]
    assert len(trimmed_tight) == 3


def test_reverification_diagnostics_report_shown_ids_and_force_pin_categories():
    store = [
        _make_store_item("E1", "old.example", ["sq1"], batch_index=0, rank=1),
        _make_store_item("E2", "new.example", ["sq1"], batch_index=1, rank=1),
    ]
    report = VerificationReport(
        claims=[Claim(claim="C", sub_query="sq1", supporting_ids=["E1"],
                      contradicting_ids=[], status="single_source", note="")],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="medium", summary="s",
    )
    items, diagnostics = select_for_reverification_with_diagnostics(
        store, ["sq1"], report, {"rq": ["E2"]}
    )
    assert [item.id for item in items] == diagnostics["shown_to_verifier_ids"]
    assert diagnostics["stability_pinned_ids"] == ["E1"]
    assert diagnostics["new_evidence_pinned_ids"] == ["E2"]


# ------------------------------------------------------------------------------
# E.4 refinement_verification tests
# ------------------------------------------------------------------------------


def test_refinement_verification_passes_original_sub_queries_and_records_metrics():
    """10 & 18. cross_verification receives original sub_queries only; RefinementRecord tracks counts & timings."""
    orig_sqs = ["sq1", "sq2"]
    store = [
        _make_store_item("E1", "a.com", ["sq1"], batch_index=0, rank=1),
        _make_store_item("E2", "b.com", ["rq1", "sq2"], batch_index=1, rank=1),
    ]
    prev_report = VerificationReport(
        claims=[Claim(claim="C1", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=[], status="single_source", note="")],
        conflicts=[],
        uncovered_sub_queries=["sq2"],
        overall_reliability="low",
        summary="before",
    )
    after_report = VerificationReport(
        claims=[
            Claim(claim="C1", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=[], status="single_source", note=""),
            Claim(claim="C2", sub_query="sq2", supporting_ids=["E2"], contradicting_ids=[], status="single_source", note=""),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="after",
    )
    state = {
        **create_initial_state("Q"),
        "difficulty": "deep",
        "sub_queries": orig_sqs,
        "evidence_store": store,
        "verification_report": prev_report,
        "refinement_plan": [
            RefinementQuery(query="rq1", trigger="uncovered", target="sq2", target_sub_query="sq2", strategy="reformulate", rationale="r")
        ],
        "last_new_evidence_ids": {"rq1": ["E2"]},
        "last_refinement_kept_items": [{"query": "rq1", "semantic_score": 0.8, "disposition": "kept"}],
        "last_refinement_dropped_items": [{"query": "rq1", "semantic_score": 0.2, "disposition": "below_semantic_threshold"}],
        "last_claims_before": [{"claim": "C1", "sub_query": "sq1", "status": "single_source", "cited_ids": ["E1"]}],
        "trigger_fingerprints": ["uncovered:sq2"],
        "round_timings": {"planner": 0.4, "search": 0.6},
        "iteration_count": 0,
    }
    with patch("research_agent.nodes.refinement_verification.cross_verification", wraps=cross_verification) as spy_cv:
        out = refinement_verification(state, llm=_SequenceLLM([after_report]))

    assert spy_cv.call_args.args[0]["sub_queries"] == orig_sqs
    assert out["iteration_count"] == 1
    assert out["stop_reason"] is None
    rec = out["refinement_history"][0]
    assert isinstance(rec, RefinementRecord)
    assert rec.status_counts_before == {"consistent": 0, "contradicted": 0, "single_source": 1}
    assert rec.status_counts_after == {"consistent": 0, "contradicted": 0, "single_source": 2}
    assert rec.items_added == 1
    assert rec.items_retagged == 0
    assert rec.open_issues_before == 2
    assert rec.uncovered_count_before == 1
    assert rec.contradicted_count_before == 0
    assert rec.uncovered_count_after == 0
    assert rec.contradicted_count_after == 0
    assert rec.llm_rating == "medium"
    assert rec.final_rating == "low"
    assert rec.shown_to_verifier_ids == ["E1", "E2"]
    assert rec.stability_pinned_ids == ["E1"]
    assert rec.new_evidence_pinned_ids == ["E2"]
    assert rec.organization_pinned_ids == []
    assert rec.timings["planner"] == 0.4
    assert rec.timings["search"] == 0.6
    assert "reverification" in rec.timings
    assert rec.claims_before == [{"claim": "C1", "sub_query": "sq1", "status": "single_source", "cited_ids": ["E1"]}]
    assert rec.claims_after[-1]["claim"] == "C2"
    assert rec.kept_items[0]["semantic_score"] == 0.8
    assert rec.dropped_items[0]["semantic_score"] == 0.2


def test_refinement_verification_failure_keeps_previous_report_and_stops():
    """16. Re-verification failure (CrossVerificationError) keeps prior report and STOPs with reverification_failed."""
    orig_sqs = ["sq1"]
    store = [
        _make_store_item("E1", "a.com", ["sq1"], batch_index=0, rank=1),
        _make_store_item("E2", "b.com", ["rq1", "sq1"], batch_index=1, rank=1),
    ]
    prev_report = VerificationReport(
        claims=[Claim(claim="C1", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=[], status="single_source", note="")],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="prev",
    )
    state = {
        **create_initial_state("Q"),
        "difficulty": "deep",
        "sub_queries": orig_sqs,
        "evidence_store": store,
        "verification_report": prev_report,
        "refinement_plan": [
            RefinementQuery(query="rq1", trigger="single_source", target="C1", target_sub_query="sq1", strategy="find_corroboration", rationale="r")
        ],
        "last_new_evidence_ids": {"rq1": ["E2"]},
        "round_timings": {"planner": 0.2, "search": 0.3},
        "iteration_count": 0,
    }
    failing_llm = _SequenceLLM([RuntimeError("503 outage"), RuntimeError("503 outage")])
    out = refinement_verification(state, llm=failing_llm)
    assert out["verification_report"] == prev_report
    assert out["stop_reason"] == "reverification_failed"
    assert len(out["unresolved_issues"]) == 1
    assert out["refinement_history"][0].stop_reason == "reverification_failed"


# ------------------------------------------------------------------------------
# End-to-end graph loop tests (E.5 + 8.6 #11-23)
# ------------------------------------------------------------------------------


def _run_deep_graph_with_mocks(
    *,
    sub_queries: list[str],
    initial_tavily: dict[str, list[dict] | Exception],
    verifications: list[VerificationReport | Exception],
    refinement_plans: list[RefinementPlan | Exception],
    refinement_tavily: dict[str, list[dict] | Exception],
):
    tavily_combined = _ScriptedTavily({**initial_tavily, **refinement_tavily})
    qu_llm = _SequenceLLM([QueryAnalysis(intent="comparative", entities=["A", "B"], constraints=[])])
    router_llm = _SequenceLLM([DifficultyClassification(difficulty="deep", reasoning="Deep")])
    planner_llm = _SequenceLLM([ResearchPlan(plan="Plan", sub_queries=sub_queries)])
    cv_llm = _SequenceLLM(verifications)
    rp_llm = _SequenceLLM(refinement_plans)

    with patch("research_agent.nodes.query_understanding.get_structured_llm", return_value=qu_llm), \
         patch("research_agent.nodes.difficulty_router.get_structured_llm", return_value=router_llm), \
         patch("research_agent.nodes.planner.get_structured_llm", return_value=planner_llm), \
         patch("research_agent.nodes.search_tracks.get_tavily_client", return_value=tavily_combined), \
         patch("research_agent.nodes.refinement_search.get_tavily_client", return_value=tavily_combined), \
         patch("research_agent.nodes.hybrid_retrieval.get_embedding_model", return_value=_MockEmbeddingModel()), \
         patch("research_agent.nodes.cross_verification.get_structured_llm", return_value=cv_llm), \
         patch("research_agent.nodes.refinement_planner.get_structured_llm", return_value=rp_llm), \
         patch("research_agent.nodes.evidence_store.evidence_store_node") as mock_es_node:
        app = build_graph()
        final_state = app.invoke(
            create_initial_state("Deep research test query"),
            config=get_graph_invoke_config(),
        )
        return final_state, mock_es_node


def test_e2e_uncovered_sub_query_resolved_and_consistent_loop_stops_sufficient():
    """11 & 12 & 19. Uncovered + single_source loop resolves to consistent -> STOP sufficient; evidence_store_node never called in loop; content untouched."""
    sqs = ["sq1", "sq2"]
    long_content = "Full detailed primary report text " * 25
    initial_tavily = {
        "sq1": [{"url": "https://a.com/1", "title": "A1", "content": long_content}],
        "sq2": [],  # sq2 uncovered initially
    }
    r1 = VerificationReport(
        claims=[Claim(claim="Fact 1", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=[], status="single_source", note="One domain")],
        conflicts=[],
        uncovered_sub_queries=["sq2"],
        overall_reliability="low",
        summary="sq1 single_source, sq2 uncovered.",
    )
    rp1 = RefinementPlan(
        queries=[
            RefinementQuery(query="rq_sq2", trigger="uncovered", target="sq2", target_sub_query="sq2", strategy="reformulate", rationale="Cover sq2."),
            RefinementQuery(query="rq_sq1", trigger="single_source", target="Fact 1", target_sub_query="sq1", strategy="find_corroboration", rationale="Corroborate sq1."),
        ]
    )
    ref_tavily = {
        "rq_sq2": [
            {"url": "https://b.org/2", "title": "B2", "content": "Sq2 source 1"},
            {"url": "https://c.org/3", "title": "C3", "content": "Sq2 source 2"},
        ],
        "rq_sq1": [
            {"url": "https://d.org/4", "title": "D4", "content": "Sq1 independent corroboration"},
        ],
    }
    r2 = VerificationReport(
        claims=[
            Claim(claim="Fact 1", sub_query="sq1", supporting_ids=["E1", "E3"], contradicting_ids=[], status="consistent", note=""),
            Claim(claim="Fact 2", sub_query="sq2", supporting_ids=["E2", "E4"], contradicting_ids=[], status="consistent", note=""),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="All consistent.",
    )

    final_state, mock_es_node = _run_deep_graph_with_mocks(
        sub_queries=sqs,
        initial_tavily=initial_tavily,
        verifications=[r1, r2],
        refinement_plans=[rp1],
        refinement_tavily=ref_tavily,
    )
    mock_es_node.assert_not_called()
    assert final_state["stop_reason"] == "sufficient"
    assert final_state["iteration_count"] == 1
    assert final_state["verification_report"].uncovered_sub_queries == []
    assert final_state["evidence_store"][0].content == long_content
    assert len(final_state["refinement_history"]) == 1
    assert final_state["refinement_history"][0].items_added == 3


def test_e2e_contradicted_loop_resolved():
    """13. Contradicted claim on pass 1 resolved by primary source in round 2 -> STOP sufficient."""
    sqs = ["sq1", "sq2"]
    initial_tavily = {
        "sq1": [
            {"url": "https://a.com/1", "title": "A1", "content": "Value is 10"},
            {"url": "https://b.com/2", "title": "B2", "content": "Value is 20"},
        ],
        # Same page, so sq2 is covered without adding evidence.
        "sq2": [{"url": "https://a.com/1", "title": "A1", "content": "Value is 10"}],
    }
    r1 = VerificationReport(
        claims=[
            Claim(claim="Value is 10", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=["E2"], status="contradicted", note="10 vs 20"),
            Claim(claim="Other fact", sub_query="sq2", supporting_ids=["E1", "E2"], status="consistent", note=""),
        ],
        conflicts=["10 vs 20"],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="Conflict.",
    )
    rp1 = RefinementPlan(
        queries=[
            RefinementQuery(query="official regulator value", trigger="contradicted", target="Value is 10", target_sub_query="sq1", strategy="find_primary_source", rationale="Resolve conflict."),
        ]
    )
    ref_tavily = {
        "official regulator value": [{"url": "https://gov.org/official", "title": "Official", "content": "Official value is 10"}]
    }
    r2 = VerificationReport(
        claims=[
            Claim(claim="Value is 10", sub_query="sq1", supporting_ids=["E1", "E3"], contradicting_ids=[], status="consistent", note=""),
            Claim(claim="Other fact", sub_query="sq2", supporting_ids=["E1", "E2"], status="consistent", note=""),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="Resolved.",
    )

    final_state, _ = _run_deep_graph_with_mocks(
        sub_queries=sqs,
        initial_tavily=initial_tavily,
        verifications=[r1, r2],
        refinement_plans=[rp1],
        refinement_tavily=ref_tavily,
    )
    assert final_state["stop_reason"] == "sufficient"
    assert final_state["iteration_count"] == 1


def test_e2e_changing_problems_terminates_at_budget_exhausted(monkeypatch):
    """14. A loop that changes the problem set without becoming clean stops at MAX_ITERATIONS with budget_exhausted."""
    monkeypatch.setattr(refinement_config, "MAX_ITERATIONS", 2)
    sqs = ["sq1", "sq2"]
    initial_tavily = {
        "sq1": [{"url": "https://a.com/1", "title": "A1", "content": "c1"}],
        "sq2": [{"url": "https://b.com/2", "title": "B2", "content": "c2"}],
    }
    r0 = VerificationReport(
        claims=[Claim(claim="C1", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=[], status="single_source", note="")],
        conflicts=[],
        uncovered_sub_queries=["sq2"],
        overall_reliability="low",
        summary="s0",
    )
    r1_changed = VerificationReport(
        claims=[
            Claim(claim="C1", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=["E3"], status="contradicted", note="c"),
            Claim(claim="C2", sub_query="sq2", supporting_ids=["E2", "E4"], contradicting_ids=[], status="consistent", note=""),
        ],
        conflicts=["c"],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s1",
    )
    r2_changed = VerificationReport(
        claims=[
            Claim(claim="C1", sub_query="sq1", supporting_ids=["E1", "E3"], contradicting_ids=[], status="consistent", note=""),
            Claim(claim="C2", sub_query="sq2", supporting_ids=["E2"], contradicting_ids=["E4"], status="contradicted", note="c2"),
        ],
        conflicts=["c2"],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s2",
    )
    rp1 = RefinementPlan(queries=[RefinementQuery(query="rq1", trigger="uncovered", target="sq2", target_sub_query="sq2", strategy="reformulate", rationale="r")])
    rp2 = RefinementPlan(queries=[RefinementQuery(query="rq2", trigger="contradicted", target="C1", target_sub_query="sq1", strategy="find_primary_source", rationale="r")])
    ref_tavily = {
        "rq1": [{"url": "https://c.org/3", "title": "C3", "content": "c3"}, {"url": "https://d.org/4", "title": "D4", "content": "c4"}],
        "rq2": [{"url": "https://e.org/5", "title": "E5", "content": "c5"}],
    }

    final_state, _ = _run_deep_graph_with_mocks(
        sub_queries=sqs,
        initial_tavily=initial_tavily,
        verifications=[r0, r1_changed, r2_changed],
        refinement_plans=[rp1, rp2],
        refinement_tavily=ref_tavily,
    )
    assert final_state["stop_reason"] == "budget_exhausted"
    assert final_state["iteration_count"] == refinement_config.MAX_ITERATIONS
    assert len(final_state["unresolved_issues"]) == 1


def test_e2e_same_problems_at_iteration_1_stops_no_progress():
    """15. Identical trigger fingerprint after round 1 stops immediately at iteration 1 with no_progress."""
    sqs = ["sq1", "sq2"]
    initial_tavily = {sq: [{"url": "https://a.com/1", "title": "A1", "content": "c1"}] for sq in sqs}
    r0 = VerificationReport(
        claims=[
            Claim(claim="C1", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=[], status="single_source", note=""),
            Claim(claim="C2", sub_query="sq2", supporting_ids=["E1"], status="single_source", note=""),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="s0",
    )
    r1 = VerificationReport(
        claims=[
            Claim(claim="C1 reworded", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=[], status="single_source", note="still single"),
            Claim(claim="C2 reworded", sub_query="sq2", supporting_ids=["E1"], status="single_source", note=""),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="s1",
    )
    rp1 = RefinementPlan(queries=[RefinementQuery(query="rq1", trigger="single_source", target="C1", target_sub_query="sq1", strategy="find_corroboration", rationale="r")])
    ref_tavily = {"rq1": [{"url": "https://b.org/2", "title": "B2", "content": "c2"}]}

    final_state, _ = _run_deep_graph_with_mocks(
        sub_queries=sqs,
        initial_tavily=initial_tavily,
        verifications=[r0, r1],
        refinement_plans=[rp1],
        refinement_tavily=ref_tavily,
    )
    assert final_state["stop_reason"] == "no_progress"
    assert final_state["iteration_count"] == 1


def test_e2e_total_and_partial_search_failure():
    """17. Total search failure stops with search_failed; partial search failure continues loop."""
    sqs = ["sq1", "sq2"]
    initial_tavily = {
        "sq1": [
            {"url": "https://a.com/1", "title": "A1", "content": "c1"},
            {"url": "https://b.com/1b", "title": "B1b", "content": "c1b"},
        ],
        "sq2": [],
    }
    r0 = VerificationReport(
        claims=[Claim(claim="C1", sub_query="sq1", supporting_ids=["E1", "E2"], contradicting_ids=[], status="consistent", note="")],
        conflicts=[],
        uncovered_sub_queries=["sq2"],
        overall_reliability="low",
        summary="s0",
    )
    rp_total = RefinementPlan(
        queries=[RefinementQuery(query="rq_fail", trigger="uncovered", target="sq2", target_sub_query="sq2", strategy="reformulate", rationale="r")]
    )
    final_fail, _ = _run_deep_graph_with_mocks(
        sub_queries=sqs,
        initial_tavily=initial_tavily,
        verifications=[r0],
        refinement_plans=[rp_total],
        refinement_tavily={"rq_fail": RuntimeError("Tavily outage")},
    )
    assert final_fail["stop_reason"] == "search_failed"
    assert len(final_fail["unresolved_issues"]) == 1

    rp_partial = RefinementPlan(
        queries=[
            RefinementQuery(query="rq_fail", trigger="uncovered", target="sq2", target_sub_query="sq2", strategy="reformulate", rationale="r"),
            RefinementQuery(query="rq_ok", trigger="uncovered", target="sq2", target_sub_query="sq2", strategy="reformulate", rationale="r2"),
        ]
    )
    r1_ok = VerificationReport(
        claims=[
            Claim(claim="C1", sub_query="sq1", supporting_ids=["E1", "E2"], contradicting_ids=[], status="consistent", note=""),
            Claim(claim="C2", sub_query="sq2", supporting_ids=["E3", "E4"], contradicting_ids=[], status="consistent", note=""),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="Recovered via partial search.",
    )
    final_partial, _ = _run_deep_graph_with_mocks(
        sub_queries=sqs,
        initial_tavily=initial_tavily,
        verifications=[r0, r1_ok],
        refinement_plans=[rp_partial],
        refinement_tavily={
            "rq_fail": RuntimeError("Partial outage"),
            "rq_ok": [
                {"url": "https://c.org/3", "title": "C3", "content": "c3"},
                {"url": "https://d.org/4", "title": "D4", "content": "c4"},
            ],
        },
    )
    assert final_partial["stop_reason"] == "sufficient"
    assert final_partial["iteration_count"] == 1


def test_shallow_and_direct_paths_make_zero_refinement_calls():
    """20. Shallow and direct paths never invoke sufficiency_check or any refinement node."""
    with patch("research_agent.nodes.query_understanding.get_structured_llm", return_value=_SequenceLLM([QueryAnalysis(intent="factual", entities=["Paris"], constraints=[])])), \
         patch("research_agent.nodes.difficulty_router.get_structured_llm", return_value=_SequenceLLM([DifficultyClassification(difficulty="shallow", reasoning="Shallow")])), \
         patch("research_agent.nodes.search_tracks.get_tavily_client", return_value=_ScriptedTavily({"Paris?": [{"url": "https://a.com/p", "title": "P", "content": "Paris"}]})), \
         patch("research_agent.graph.sufficiency_check") as m_sc, \
         patch("research_agent.graph.refinement_planner") as m_rp, \
         patch("research_agent.graph.refinement_search") as m_rs, \
         patch("research_agent.graph.refinement_verification") as m_rv:
        app = build_graph()
        out = app.invoke(create_initial_state("Paris?"), config=get_graph_invoke_config())
        assert out["difficulty"] == "shallow"
        m_sc.assert_not_called()
        m_rp.assert_not_called()
        m_rs.assert_not_called()
        m_rv.assert_not_called()

    with patch("research_agent.nodes.query_understanding.get_structured_llm", return_value=_SequenceLLM([QueryAnalysis(intent="factual", entities=[], constraints=[])])), \
         patch("research_agent.nodes.difficulty_router.get_structured_llm", return_value=_SequenceLLM([DifficultyClassification(difficulty="direct", reasoning="Direct")])), \
         patch("research_agent.nodes.direct_answer.get_structured_llm", return_value=_SequenceLLM([DirectAnswer(answer="4", confidence="high")])), \
         patch("research_agent.graph.sufficiency_check") as m_sc, \
         patch("research_agent.graph.refinement_planner") as m_rp, \
         patch("research_agent.graph.refinement_search") as m_rs, \
         patch("research_agent.graph.refinement_verification") as m_rv:
        app = build_graph()
        out = app.invoke(create_initial_state("2+2?"), config=get_graph_invoke_config())
        assert out["difficulty"] == "direct"
        m_sc.assert_not_called()
        m_rp.assert_not_called()
        m_rs.assert_not_called()
        m_rv.assert_not_called()


def test_recursion_limit_scales_with_max_iterations_6(monkeypatch):
    """21. With MAX_ITERATIONS=6, a 6-round loop completes cleanly using get_graph_invoke_config() without GraphRecursionError."""
    monkeypatch.setattr(refinement_config, "MAX_ITERATIONS", 6)
    cfg = get_graph_invoke_config()
    assert cfg["recursion_limit"] == 8 + 4 * 6 + refinement_config.RECURSION_LIMIT_MARGIN

    sqs = ["sq1", "sq2", "sq3"]
    initial_tavily = {sq: [{"url": f"https://{sq}.com/1", "title": sq, "content": sq}] for sq in sqs}

    # Best rank per sub-query rises every round, so no_progress never fires; sq3 always stays open.
    statuses = [
        ("contradicted", None, None),
        ("contradicted", "contradicted", None),
        ("contradicted", "contradicted", "contradicted"),
        ("single_source", "contradicted", "contradicted"),
        ("single_source", "single_source", "contradicted"),
        ("consistent", "single_source", "contradicted"),
        ("consistent", "consistent", "contradicted"),
    ]
    verifications = [
        VerificationReport(
            claims=[
                Claim(
                    claim=f"Claim on {sq}", sub_query=sq, status=status, note="n",
                    supporting_ids=["E1", "E2"] if status == "consistent" else ["E1"],
                    contradicting_ids=["E2"] if status == "contradicted" else [],
                )
                for sq, status in zip(sqs, round_statuses) if status
            ],
            conflicts=["c"], uncovered_sub_queries=[], overall_reliability="low", summary="s",
        )
        for round_statuses in statuses
    ]

    ref_plans = [
        RefinementPlan(queries=[RefinementQuery(query=f"rq_round_{i}", trigger="uncovered" if i < 2 else "contradicted", target="sq3" if i < 2 else "Claim on sq3", target_sub_query="sq3", strategy="reformulate" if i < 2 else "find_primary_source", rationale="r")])
        for i in range(6)
    ]
    ref_tavily = {
        f"rq_round_{i}": [{"url": f"https://new{i}.org/item", "title": f"N{i}", "content": f"Body {i}"}]
        for i in range(6)
    }

    final_state, _ = _run_deep_graph_with_mocks(
        sub_queries=sqs,
        initial_tavily=initial_tavily,
        verifications=verifications,
        refinement_plans=ref_plans,
        refinement_tavily=ref_tavily,
    )
    assert final_state["stop_reason"] == "budget_exhausted"
    assert final_state["iteration_count"] == 6
    assert len(final_state["refinement_history"]) == 6


def test_no_new_evidence_advances_iteration_count_but_carried_round_is_the_report_round():
    """iteration_count advances although no report was produced, so 'round N' must not use it."""
    merged = VerificationReport(
        claims=[Claim(claim="Stable", sub_query="sq1", supporting_ids=["E1", "E2"], status="consistent", note="")],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="medium", summary="round 0",
    )
    latest = VerificationReport(
        claims=[Claim(claim="Conflict", sub_query="sq1", supporting_ids=["E1"], contradicting_ids=["E3"],
                      status="contradicted", note="n")],
        conflicts=["c"], uncovered_sub_queries=["sq2"], overall_reliability="low", summary="round 1",
    )
    state = {
        **create_initial_state("Q"),
        "difficulty": "deep",
        "sub_queries": ["sq1", "sq2"],
        "verification_report": merged,
        "discarded_verification_report": latest,
        "iteration_count": 1,
        "refinement_history": [RefinementRecord(
            iteration=1, items_added=1, items_retagged=0, trigger_fingerprint="fp",
            claims_before=snapshot_claims(merged), claims_after=snapshot_claims(latest),
        )],
        "refinement_plan": [RefinementQuery(
            query="rq2", trigger="contradicted", target="Conflict", target_sub_query="sq1",
            strategy="find_primary_source", rationale="r",
        )],
    }
    out = refinement_search(state, client=_ScriptedTavily({}), embedding_model=_MockEmbeddingModel())
    assert out["stop_reason"] == "no_new_evidence"
    assert out["iteration_count"] == 2
    assert out["verification_report"] == merged
    assert out["discarded_verification_report"] == latest
    assert [c.detail for c in out["carried_conflicts"]] == ["from round 1, not in the final report"]


def _organization_pin_store():
    """Three better-ranked items squeeze out the named organization's items (E4-E6)."""
    return [
        _make_store_item("E1", "a.com", ["sq"], rank=1),
        _make_store_item("E2", "b.com", ["sq"], rank=2),
        _make_store_item("E3", "notiea.org", ["sq"], rank=3),
        _make_store_item("E4", "www.iea.org", ["sq"], rank=4),
        _make_store_item("E5", "iea.blob.core.windows.net", ["sq"], rank=5),
        _make_store_item("E6", "iea.org", ["sq"], rank=6),
    ]


@pytest.mark.parametrize(
    ("sub_query", "raw_query", "expected"),
    [
        ("sq per the International Energy Agency", "", ["E4", "E5"]),
        ("sq", "What does the IEA say?", ["E4", "E5"]),
        ("sq", "Is it a panacea?", []),
    ],
)
def test_named_organization_sources_are_pinned_up_to_two(sub_query, raw_query, expected):
    store = [item.model_copy(update={"matched_sub_queries": [sub_query]}) for item in _organization_pin_store()]
    items, diagnostics = select_for_reverification_with_diagnostics(
        store, [sub_query], None, {}, raw_query=raw_query
    )
    assert diagnostics["organization_pinned_ids"] == expected
    assert [item.id for item in items] == ["E1", "E2", "E3", *expected]
    assert diagnostics["stability_pinned_ids"] == diagnostics["new_evidence_pinned_ids"] == []


def test_organization_pins_drop_after_unpinned_and_before_other_pins():
    store = [
        *_organization_pin_store(),
        _make_store_item("E7", "old.com", ["sq"], rank=7),
        _make_store_item("E8", "new.com", ["sq"], batch_index=1, rank=1),
    ]
    report = VerificationReport(
        claims=[Claim(claim="C", sub_query="sq", supporting_ids=["E7"], status="single_source", note="")],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="medium", summary="s",
    )

    def selected_ids(hard_max):
        items, _ = select_for_reverification_with_diagnostics(
            store, ["sq"], report, {"rq": ["E8"]}, raw_query="IEA", hard_max=hard_max
        )
        return [item.id for item in items]

    assert selected_ids(4) == ["E4", "E5", "E7", "E8"]
    assert selected_ids(3) == ["E4", "E7", "E8"]
    assert selected_ids(2) == ["E7", "E8"]


def test_organization_pins_are_recorded_and_logged(caplog):
    report = VerificationReport(
        claims=[Claim(claim="C", sub_query="sq", supporting_ids=["E1"], status="single_source", note="")],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="medium", summary="s",
    )
    state = {
        **create_initial_state("What does the IEA say?"),
        "sub_queries": ["sq"],
        "evidence_store": _organization_pin_store(),
        "verification_report": report,
    }
    with caplog.at_level("INFO", logger="research_agent.nodes.refinement_verification"):
        out = refinement_verification(state, llm=_SequenceLLM([report]))
        failed = refinement_verification(state, llm=_SequenceLLM([RuntimeError("x"), RuntimeError("x")]))
    assert out["refinement_history"][0].organization_pinned_ids == ["E4", "E5"]
    assert failed["refinement_history"][0].organization_pinned_ids == ["E4", "E5"]
    assert "organization_pinned=['E4', 'E5']" in caplog.text


def _listing_state():
    return {
        **create_initial_state("Q"),
        "difficulty": "deep",
        "sub_queries": ["sq1", "sq2"],
        "verification_report": VerificationReport(
            claims=[], conflicts=[], uncovered_sub_queries=["sq1"], overall_reliability="low", summary="gap",
        ),
        "refinement_plan": [RefinementQuery(
            query="rq", trigger="uncovered", target="sq1", target_sub_query="sq1",
            strategy="reformulate", rationale="r",
        )],
    }


def test_refinement_search_drops_listing_pages_with_reason():
    listing = {"url": "https://a.com/tag/ev", "title": "EV tag", "content": "links"}
    article = {"url": "https://b.com/report", "title": "Report", "content": "facts"}
    out = refinement_search(
        _listing_state(), client=_ScriptedTavily({"rq": [listing, article]}), embedding_model=_MockEmbeddingModel()
    )
    assert out["stop_reason"] is None
    assert [item.url for item in out["evidence_store"]] == ["https://b.com/report"]
    assert out["last_refinement_dropped_items"] == [{
        "query": "rq", "url": "https://a.com/tag/ev", "title": "EV tag",
        "semantic_score": None, "disposition": "listing_page",
    }]


def test_only_listing_pages_stop_as_no_new_evidence_and_are_recorded():
    listing = {"url": "https://a.com/search?q=ev", "title": "Results", "content": "links"}
    out = refinement_search(
        _listing_state(), client=_ScriptedTavily({"rq": [listing]}), embedding_model=_MockEmbeddingModel()
    )
    assert out["stop_reason"] == "no_new_evidence"
    assert [item["disposition"] for item in out["refinement_history"][-1].dropped_items] == ["listing_page"]


def _cap_order(urls_and_scores, raw_query="What does BNEF say?", stored=()):
    """Run refinement_search on scored results for one query; return kept URLs and drop reasons."""
    raw = [
        {"sub_query": "rq", "source_url": url, "title": url, "content": "doc", "track_id": 100}
        for url, _ in urls_and_scores
    ]
    scored = [{**item, "semantic_score": score} for item, (_, score) in zip(raw, urls_and_scores)]
    store = [
        EvidenceItem(
            id=f"E{n}", url=url, normalized_url=url, domain=url.split("/")[2].removeprefix("www."), title=url,
            content="doc", matched_sub_queries=["sq2"], rank=n, retrieved_at="now",
        )
        for n, url in enumerate(stored, start=1)
    ]
    state = {**_listing_state(), "raw_query": raw_query, "evidence_store": store}
    with patch("research_agent.nodes.refinement_search.run_refinement_searches", return_value=raw), \
         patch("research_agent.nodes.refinement_search.hybrid_retrieval", return_value={"ranked_evidence": scored}):
        out = refinement_search(state)
    kept = [item["url"] for item in out["last_refinement_kept_items"]]
    return kept, {item["url"]: item["disposition"] for item in out["last_refinement_dropped_items"]}


NEWS = [("https://n1.com/a", 0.9), ("https://n2.com/a", 0.8), ("https://n3.com/a", 0.7)]


@pytest.mark.parametrize("url", [
    "https://about.bnef.com/x",
    "https://protect.checkpoint.com/v2/___https:/about.bnef.com/x___.token",
])
def test_named_organization_beats_higher_scoring_news_within_the_cap(url):
    kept, dropped = _cap_order([*NEWS, (url, 0.45)])
    assert kept == [url, "https://n1.com/a", "https://n2.com/a"]
    assert dropped == {"https://n3.com/a": "over_per_query_cap"}


def test_named_organization_gets_at_most_two_places_per_query():
    owned = [(f"https://bnef.com/{i}", 0.99 - i / 100) for i in range(3)]
    kept, dropped = _cap_order([*owned, *NEWS])
    assert kept == ["https://bnef.com/0", "https://bnef.com/1", "https://n1.com/a"]
    assert dropped["https://bnef.com/2"] == "over_organization_cap"


def test_organization_priority_needs_a_named_organization_and_the_minimum_score():
    owned = ("https://bnef.com/x", 0.45)
    assert owned[0] not in _cap_order([*NEWS, owned], raw_query="EV outlook")[0]
    assert _cap_order([*NEWS, ("https://bnef.com/x", 0.39)])[1]["https://bnef.com/x"] == "below_semantic_threshold"


def test_reverification_passes_its_pins_to_the_verifier():
    """Pinned items must not be shortened by the prompt budget."""
    report = VerificationReport(
        claims=[Claim(claim="C", sub_query="sq", supporting_ids=["E1"], status="single_source", note="")],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="medium", summary="s",
    )
    state = {
        **create_initial_state("What does the IEA say?"), "sub_queries": ["sq"],
        "evidence_store": _organization_pin_store(), "verification_report": report,
    }
    with patch(
        "research_agent.nodes.refinement_verification.cross_verification",
        return_value={**state, "verification_report": report},
    ) as verify:
        refinement_verification(state)
    assert set(verify.call_args.kwargs["pinned_ids"]) == {"E1", "E4", "E5"}


def test_pages_already_stored_do_not_use_the_places_of_an_organization():
    """The IEA's own 2024 figure was dropped, because two stored IEA pages took both places."""
    stored = ["https://www.iea.org/news/forecast", "https://www.iea.org/reports/outlook-2024"]
    new = "https://www.iea.org/news/actual"
    kept, dropped = _cap_order(
        [(stored[0], 0.746), (stored[1], 0.727), ("https://n1.com/a", 0.688), (new, 0.687)],
        raw_query="What does the IEA report?", stored=stored,
    )
    assert kept == [new, "https://n1.com/a", stored[0]]
    assert dropped == {stored[1]: "over_per_query_cap"}


def test_new_pages_of_an_organization_are_still_capped_at_two():
    owned = [(f"https://bnef.com/{i}", 0.99 - i / 100) for i in range(4)]
    kept, dropped = _cap_order([*owned, *NEWS], stored=["https://bnef.com/0"])
    assert kept == ["https://bnef.com/1", "https://bnef.com/2", "https://n1.com/a"]
    assert dropped["https://bnef.com/3"] == "over_organization_cap"
