"""Tests for LangGraph conditional routing based on difficulty."""

from unittest.mock import patch
import pytest

from research_agent.evidence_models import Claim, EvidenceItem, VerificationReport
from research_agent.graph import (
    build_graph,
    get_graph_invoke_config,
    route_after_evidence_store,
    route_by_difficulty,
    route_by_stop_reason,
    timed_cross_verification,
    timed_search_tracks,
)
from research_agent.nodes.difficulty_router import DifficultyClassification
from research_agent.nodes.direct_answer import DirectAnswer
from research_agent.nodes.planner import ResearchPlan
from research_agent.nodes.query_understanding import QueryAnalysis
from research_agent.state import ResearchState, create_initial_state


class MockRunnable:
    """Mock Runnable returning pre-defined structured output."""

    def __init__(self, response):
        self.response = response

    def invoke(self, *args, **kwargs):
        return self.response


def test_first_pass_timing_wrappers_preserve_nodes_and_capture_verification_warning():
    """Search and verification wrappers record durations while preserving their node outputs."""
    state = {**create_initial_state("Deep question"), "difficulty": "deep"}
    report = VerificationReport(
        claims=[], conflicts=["different figures"], uncovered_sub_queries=[],
        overall_reliability="low", summary="Conflict data only.",
    )
    with patch("research_agent.graph.search_tracks", return_value={**state, "evidence": []}) as search, \
         patch("research_agent.graph.cross_verification", return_value={**state, "verification_report": report}) as verify:
        after_search = timed_search_tracks(state)
        after_verification = timed_cross_verification(after_search)
    search.assert_called_once_with(state)
    verify.assert_called_once()
    assert verify.call_args.args == (after_search,)
    assert verify.call_args.kwargs == {}
    assert set(after_verification["first_pass_timings"]) == {"search", "verification"}
    assert all(value >= 0 for value in after_verification["first_pass_timings"].values())
    assert after_verification["verification_warnings"] == ["conflicts_without_contradicted_claims"]


def test_first_pass_verifier_selection_is_logged_without_changing_verifier_call(caplog):
    """The wrapper logs the normal selector result but does not supply selected_items."""
    state = {
        **create_initial_state("Deep question"),
        "difficulty": "deep",
        "sub_queries": ["sq1"],
        "evidence_store": [
            EvidenceItem(
                id="E1", url="https://a.example/1", normalized_url="https://a.example/1",
                domain="a.example", title="A", content="evidence", track_ids=[],
                matched_sub_queries=["sq1"], batch_index=0, rank=1, retrieved_at="now",
            )
        ],
    }
    report = VerificationReport(
        claims=[], conflicts=[], uncovered_sub_queries=["sq1"],
        overall_reliability="low", summary="No claims.",
    )
    with caplog.at_level("INFO", logger="research_agent.graph"), patch(
        "research_agent.graph.cross_verification",
        return_value={**state, "verification_report": report},
    ) as verify:
        timed_cross_verification(state)

    verify.assert_called_once_with(state)
    assert "shown_to_verifier=['E1']" in caplog.text
    assert "stability_pinned=[] new_evidence_pinned=[]" in caplog.text


class MockTavilySearchClient:
    """Mock Tavily client for graph routing test."""

    def search(self, query: str, max_results: int = 5):
        h = abs(hash(query))
        return {
            "results": [
                {
                    "url": f"https://source-{h % 1000}.example.com/{h}/item",
                    "title": f"Title for {query[:20]}",
                    "content": f"Content summary for {query[:20]}",
                }
            ]
        }


def test_route_by_difficulty_raises_value_error_on_invalid():
    """Verify route_by_difficulty raises ValueError if difficulty is missing or invalid."""
    with pytest.raises(ValueError) as exc_info:
        route_by_difficulty({"raw_query": "test"})
    assert "Invalid or missing difficulty" in str(exc_info.value)

    with pytest.raises(ValueError) as exc_info:
        route_by_difficulty({"raw_query": "test", "difficulty": None})
    assert "Invalid or missing difficulty" in str(exc_info.value)

    with pytest.raises(ValueError) as exc_info:
        route_by_difficulty({"raw_query": "test", "difficulty": "unknown_tier"})
    assert "Expected one of 'shallow', 'direct', or 'deep'" in str(exc_info.value)


def test_graph_conditional_routing_shallow():
    """Verify build_graph routes 'shallow' queries to shallow_search and populates evidence."""
    mock_query_output = QueryAnalysis(
        intent="factual",
        entities=["test entity"],
        constraints=[],
    )
    mock_router_output = DifficultyClassification(
        difficulty="shallow",
        reasoning="Classified as shallow",
    )
    mock_tavily = MockTavilySearchClient()

    with patch(
        "research_agent.nodes.query_understanding.get_structured_llm",
        return_value=MockRunnable(mock_query_output),
    ), patch(
        "research_agent.nodes.difficulty_router.get_structured_llm",
        return_value=MockRunnable(mock_router_output),
    ), patch(
        "research_agent.nodes.search_tracks.get_tavily_client",
        return_value=mock_tavily,
    ), patch(
        "research_agent.graph.cross_verification",
    ) as mock_cv_node:
        app = build_graph()
        initial_state = create_initial_state("Test query for shallow")
        final_state = app.invoke(initial_state, config=get_graph_invoke_config())

        mock_cv_node.assert_not_called()
        assert final_state["difficulty"] == "shallow"
        assert "evidence" in final_state
        assert len(final_state["evidence"]) > 0
        assert all(item["track_id"] == 0 for item in final_state["evidence"])
        assert "evidence_store" in final_state
        assert len(final_state["evidence_store"]) == len(final_state["evidence"])
        assert all(isinstance(item, EvidenceItem) for item in final_state["evidence_store"])
        assert [item.id for item in final_state["evidence_store"]] == ["E1"]
        assert final_state["evidence_store"][0].track_ids == []
        assert final_state["evidence_store"][0].matched_sub_queries == []
        assert final_state.get("verification_report") is None
        assert final_state.get("answer") is None


def test_graph_conditional_routing_direct():
    """Verify build_graph routes 'direct' queries to direct_answer and populates answer with empty evidence."""
    mock_query_output = QueryAnalysis(
        intent="factual",
        entities=["test entity"],
        constraints=[],
    )
    mock_router_output = DifficultyClassification(
        difficulty="direct",
        reasoning="Classified as direct",
    )
    mock_direct_output = DirectAnswer(
        answer="Direct answer content.",
        confidence="high",
    )

    with patch(
        "research_agent.nodes.query_understanding.get_structured_llm",
        return_value=MockRunnable(mock_query_output),
    ), patch(
        "research_agent.nodes.difficulty_router.get_structured_llm",
        return_value=MockRunnable(mock_router_output),
    ), patch(
        "research_agent.nodes.direct_answer.get_structured_llm",
        return_value=MockRunnable(mock_direct_output),
    ), patch(
        "research_agent.graph.cross_verification",
    ) as mock_cv_node:
        app = build_graph()
        initial_state = create_initial_state("Test query for direct")
        final_state = app.invoke(initial_state, config=get_graph_invoke_config())

        mock_cv_node.assert_not_called()
        assert final_state["difficulty"] == "direct"
        assert isinstance(final_state.get("answer"), str)
        assert len(final_state["answer"]) > 0
        assert final_state["evidence"] == []
        assert final_state["evidence_store"] == []
        assert final_state.get("verification_report") is None


def test_graph_conditional_routing_deep_reaches_search_tracks():
    """Verify build_graph routes 'deep' queries to planner then search_tracks and populates evidence."""
    mock_query_output = QueryAnalysis(
        intent="comparative",
        entities=["United States", "Japan"],
        constraints=[],
    )
    mock_router_output = DifficultyClassification(
        difficulty="deep",
        reasoning="Multi-entity comparative study requiring decomposition.",
    )
    expected_plan = "Analyze US and Japanese fiscal/monetary frameworks, then compare direct outcomes."
    expected_sub_queries = [
        "What are the foundational macroeconomic and monetary policies of the United States?",
        "What are the core economic and monetary policies of Japan?",
        "How do the economic outcomes and debt dynamics of the US and Japan directly compare?",
    ]
    mock_planner_output = ResearchPlan(
        plan=expected_plan,
        sub_queries=expected_sub_queries,
    )
    mock_tavily = MockTavilySearchClient()

    class MockEmbeddingModel:
        def encode(self, texts, show_progress_bar=False):
            if isinstance(texts, str):
                return [1.0, 0.0, 0.0]
            return [[1.0, 0.0, 0.0] for _ in texts]

    mock_verification_output = VerificationReport(
        claims=[
            Claim(
                claim="US policy evidence found.",
                sub_query=expected_sub_queries[0],
                supporting_ids=["E1", "E2"],
                contradicting_ids=[],
                status="consistent",
                note="",
            ),
            Claim(
                claim="Japan policy evidence found.",
                sub_query=expected_sub_queries[1],
                supporting_ids=["E2", "E3"],
                contradicting_ids=[],
                status="consistent",
                note="",
            ),
            Claim(
                claim="Comparative evidence found.",
                sub_query=expected_sub_queries[2],
                supporting_ids=["E3"],
                contradicting_ids=[],
                status="single_source",
                note="Single source.",
            ),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="Verified 2 consistent and 1 single-source claim.",
    )

    with patch(
        "research_agent.nodes.query_understanding.get_structured_llm",
        return_value=MockRunnable(mock_query_output),
    ), patch(
        "research_agent.nodes.difficulty_router.get_structured_llm",
        return_value=MockRunnable(mock_router_output),
    ), patch(
        "research_agent.nodes.planner.get_structured_llm",
        return_value=MockRunnable(mock_planner_output),
    ), patch(
        "research_agent.nodes.search_tracks.get_tavily_client",
        return_value=mock_tavily,
    ), patch(
        "research_agent.nodes.hybrid_retrieval.get_embedding_model",
        return_value=MockEmbeddingModel(),
    ), patch(
        "research_agent.nodes.cross_verification.get_structured_llm",
        return_value=MockRunnable(mock_verification_output),
    ):
        app = build_graph()
        initial_state = create_initial_state("Compare the economic policies of the United States and Japan")
        final_state = app.invoke(initial_state, config=get_graph_invoke_config())

        # Assert final state contains correct classification and planner output
        assert final_state["difficulty"] == "deep"
        assert final_state["plan"] == expected_plan
        assert final_state["sub_queries"] == expected_sub_queries
        assert len(final_state["sub_queries"]) == 3

        # Assert search_tracks node ran and populated evidence
        assert "evidence" in final_state
        assert len(final_state["evidence"]) == 3
        track_ids = {item["track_id"] for item in final_state["evidence"]}
        assert track_ids == {0, 1, 2}

        # Assert hybrid_retrieval node ran and populated ranked_evidence
        assert "ranked_evidence" in final_state
        assert len(final_state["ranked_evidence"]) == 3
        assert final_state["ranked_evidence"][0]["rank"] == 1

        # Assert evidence_store node ran and populated EvidenceItem records
        assert "evidence_store" in final_state
        assert len(final_state["evidence_store"]) == 3
        assert [item.id for item in final_state["evidence_store"]] == ["E1", "E2", "E3"]
        assert all(isinstance(item, EvidenceItem) for item in final_state["evidence_store"])
        assert all(len(item.matched_sub_queries) >= 1 for item in final_state["evidence_store"])

        # Assert cross_verification node ran and populated verification_report
        assert isinstance(final_state.get("verification_report"), VerificationReport)
        assert len(final_state["verification_report"].claims) == 3
        assert final_state["verification_report"].overall_reliability == "medium"
        assert final_state.get("answer") is None


def test_graph_topology_includes_evidence_store_and_cross_verification_edges():
    """Verify compiled graph routes deep through Stage 7 loop and every route through synthesis."""
    app = build_graph()
    graph_repr = app.get_graph()
    edges = {(edge.source, edge.target) for edge in graph_repr.edges}

    assert "evidence_store" in graph_repr.nodes
    assert "cross_verification" in graph_repr.nodes
    assert "sufficiency_check" in graph_repr.nodes
    assert "refinement_planner" in graph_repr.nodes
    assert "refinement_search" in graph_repr.nodes
    assert "refinement_verification" in graph_repr.nodes

    assert ("shallow_search", "evidence_store") in edges
    assert ("hybrid_retrieval", "evidence_store") in edges
    assert ("evidence_store", "cross_verification") in edges
    assert ("evidence_store", "source_quality") in edges
    assert ("source_quality", "synthesis") in edges
    assert ("evidence_store", "__end__") not in edges
    assert ("cross_verification", "sufficiency_check") in edges
    assert ("cross_verification", "__end__") not in edges
    assert ("sufficiency_check", "refinement_planner") in edges
    assert ("sufficiency_check", "synthesis") in edges
    assert ("sufficiency_check", "__end__") not in edges
    assert ("refinement_planner", "refinement_search") in edges
    assert ("refinement_planner", "synthesis") in edges
    assert ("refinement_planner", "__end__") not in edges
    assert ("refinement_search", "refinement_verification") in edges
    assert ("refinement_search", "synthesis") in edges
    assert ("refinement_search", "__end__") not in edges
    assert ("refinement_verification", "sufficiency_check") in edges
    assert ("refinement_verification", "synthesis") in edges
    assert ("refinement_verification", "__end__") not in edges
    assert ("synthesis", "__end__") in edges
    assert ("direct_answer", "synthesis") in edges
    assert ("direct_answer", "shallow_search") in edges
    assert ("direct_answer", "__end__") not in edges
    assert ("shallow_search", "__end__") not in edges
    assert ("hybrid_retrieval", "__end__") not in edges

    assert route_after_evidence_store({"difficulty": "deep"}) == "cross_verification"
    assert route_after_evidence_store({"difficulty": "shallow"}) == "source_quality"
    assert route_by_stop_reason({"stop_reason": None}) == "continue"
    assert route_by_stop_reason({"stop_reason": "sufficient"}) == "synthesis"
