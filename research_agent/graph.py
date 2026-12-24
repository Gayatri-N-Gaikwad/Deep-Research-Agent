"""LangGraph construction and compilation for the research agent pipeline."""

import logging
import time
from typing import Any, Optional

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from research_agent.nodes.cross_verification import cross_verification, select_first_pass
from research_agent.nodes.difficulty_router import difficulty_router
from research_agent.nodes.direct_answer import direct_answer
from research_agent.nodes.evidence_store import evidence_store_node
from research_agent.nodes.hybrid_retrieval import hybrid_retrieval
from research_agent.nodes.planner import planner
from research_agent.nodes.query_understanding import query_understanding
from research_agent.nodes.refinement_planner import refinement_planner
from research_agent.nodes.refinement_search import refinement_search
from research_agent.nodes.refinement_verification import refinement_verification
from research_agent.nodes.search_tracks import search_tracks
from research_agent.nodes.shallow_search import shallow_search
from research_agent.nodes.sufficiency_check import sufficiency_check, verification_warnings_for
from research_agent.refinement_config import get_recursion_limit
from research_agent.state import ResearchState

logger = logging.getLogger(__name__)


def _timed_first_pass_node(node_name: str, node, state: ResearchState) -> ResearchState:
    """Time one first-pass node while retaining its public graph node name."""
    started = time.perf_counter()
    result = node(state)
    elapsed = round(time.perf_counter() - started, 3)
    timings = dict(result.get("first_pass_timings") or state.get("first_pass_timings") or {})
    timings[node_name] = elapsed
    logger.info("%s completed in %.3fs.", node_name, elapsed)
    updates: dict[str, Any] = {"first_pass_timings": timings}
    if node_name == "verification" and result.get("verification_report") is not None:
        updates["verification_warnings"] = verification_warnings_for(result["verification_report"])
    return {**result, **updates}


def timed_search_tracks(state: ResearchState) -> ResearchState:
    """Time first-pass search_tracks without changing its node name or behavior."""
    return _timed_first_pass_node("search", search_tracks, state)


def timed_cross_verification(state: ResearchState) -> ResearchState:
    """Log the deterministic first-pass selection, then let the verifier select as usual."""
    selected, organization_pins = select_first_pass(
        state.get("evidence_store", []) or [],
        state.get("sub_queries", []) or [],
        state.get("raw_query", "") or "",
    )
    shown_ids = [item.id for item in selected]
    logger.info(
        "cross_verification first pass shown_to_verifier=%s stability_pinned=[] new_evidence_pinned=[] "
        "organization_pinned=%s",
        shown_ids,
        organization_pins,
    )
    return _timed_first_pass_node("verification", cross_verification, state)


def route_by_difficulty(state: ResearchState) -> str:
    """Route graph execution based on classified difficulty.

    Args:
        state: The current ResearchState.

    Returns:
        The difficulty string matching the branch name ('shallow', 'direct', or 'deep').

    Raises:
        ValueError: If difficulty is missing or invalid.
    """
    difficulty = state.get("difficulty")
    if difficulty not in ("shallow", "direct", "deep"):
        raise ValueError(
            f"Invalid or missing difficulty in state: '{difficulty}'. "
            "Expected one of 'shallow', 'direct', or 'deep'."
        )
    return difficulty


def route_after_evidence_store(state: ResearchState) -> str:
    """Route deep runs to cross_verification and all other paths to END."""
    if state.get("difficulty") == "deep":
        return "cross_verification"
    return END


def route_by_stop_reason(state: ResearchState) -> str:
    """Route Stage 7 refinement nodes: None means continue, any stop_reason means END."""
    if state.get("stop_reason") is None:
        return "continue"
    return END


def get_graph_invoke_config(config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Return a LangGraph invoke config with an explicit recursion_limit."""
    merged = dict(config or {})
    merged.setdefault("recursion_limit", get_recursion_limit())
    return merged


def build_graph() -> CompiledStateGraph:
    """Build and compile the Stage 7 research pipeline StateGraph.

    Constructs a StateGraph parameterized by ResearchState with:
    1. START -> query_understanding -> difficulty_router
    2. difficulty_router -> conditional routing (route_by_difficulty)
       - 'shallow' -> shallow_search -> evidence_store -> END
       - 'direct'  -> direct_answer -> END
       - 'deep'    -> planner -> search_tracks -> hybrid_retrieval -> evidence_store
                   -> cross_verification -> sufficiency_check
    3. Stage 7 refinement loop (deep only):
       - sufficiency_check:       None -> refinement_planner, else -> END
       - refinement_planner:      None -> refinement_search, else -> END
       - refinement_search:       None -> refinement_verification, else -> END
       - refinement_verification: None -> sufficiency_check, else -> END

    Returns:
        CompiledStateGraph: The compiled runnable LangGraph instance.
    """
    workflow = StateGraph(ResearchState)

    # Add pipeline nodes
    workflow.add_node("query_understanding", query_understanding)
    workflow.add_node("difficulty_router", difficulty_router)
    workflow.add_node("shallow_search", shallow_search)
    workflow.add_node("direct_answer", direct_answer)
    workflow.add_node("planner", planner)
    workflow.add_node("search_tracks", timed_search_tracks)
    workflow.add_node("hybrid_retrieval", hybrid_retrieval)
    workflow.add_node("evidence_store", evidence_store_node)
    workflow.add_node("cross_verification", timed_cross_verification)
    workflow.add_node("sufficiency_check", sufficiency_check)
    workflow.add_node("refinement_planner", refinement_planner)
    workflow.add_node("refinement_search", refinement_search)
    workflow.add_node("refinement_verification", refinement_verification)

    # Wire entry sequence
    workflow.add_edge(START, "query_understanding")
    workflow.add_edge("query_understanding", "difficulty_router")

    # Conditional branching based on difficulty
    workflow.add_conditional_edges(
        "difficulty_router",
        route_by_difficulty,
        {
            "shallow": "shallow_search",
            "direct": "direct_answer",
            "deep": "planner",
        },
    )

    # Route branches through evidence_store / cross_verification / Stage 7 loop
    workflow.add_edge("shallow_search", "evidence_store")
    workflow.add_edge("direct_answer", END)
    workflow.add_edge("planner", "search_tracks")
    workflow.add_edge("search_tracks", "hybrid_retrieval")
    workflow.add_edge("hybrid_retrieval", "evidence_store")
    workflow.add_conditional_edges(
        "evidence_store",
        route_after_evidence_store,
        {
            "cross_verification": "cross_verification",
            END: END,
        },
    )
    workflow.add_edge("cross_verification", "sufficiency_check")
    workflow.add_conditional_edges(
        "sufficiency_check",
        route_by_stop_reason,
        {
            "continue": "refinement_planner",
            END: END,
        },
    )
    workflow.add_conditional_edges(
        "refinement_planner",
        route_by_stop_reason,
        {
            "continue": "refinement_search",
            END: END,
        },
    )
    workflow.add_conditional_edges(
        "refinement_search",
        route_by_stop_reason,
        {
            "continue": "refinement_verification",
            END: END,
        },
    )
    workflow.add_conditional_edges(
        "refinement_verification",
        route_by_stop_reason,
        {
            "continue": "sufficiency_check",
            END: END,
        },
    )

    return workflow.compile()
