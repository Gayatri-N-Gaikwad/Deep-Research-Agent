"""LangGraph construction and compilation for the research agent pipeline."""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from research_agent.nodes.cross_verification import cross_verification
from research_agent.nodes.difficulty_router import difficulty_router
from research_agent.nodes.direct_answer import direct_answer
from research_agent.nodes.evidence_store import evidence_store_node
from research_agent.nodes.hybrid_retrieval import hybrid_retrieval
from research_agent.nodes.planner import planner
from research_agent.nodes.query_understanding import query_understanding
from research_agent.nodes.search_tracks import search_tracks
from research_agent.nodes.shallow_search import shallow_search
from research_agent.state import ResearchState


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


def build_graph() -> CompiledStateGraph:
    """Build and compile the Stage 6b research pipeline StateGraph.

    Constructs a StateGraph parameterized by ResearchState with:
    1. START -> query_understanding
    2. query_understanding -> difficulty_router
    3. difficulty_router -> conditional routing (route_by_difficulty)
       - 'shallow' -> shallow_search -> evidence_store -> END
       - 'direct'  -> direct_answer -> END
       - 'deep'    -> planner -> search_tracks -> hybrid_retrieval -> evidence_store -> cross_verification -> END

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
    workflow.add_node("search_tracks", search_tracks)
    workflow.add_node("hybrid_retrieval", hybrid_retrieval)
    workflow.add_node("evidence_store", evidence_store_node)
    workflow.add_node("cross_verification", cross_verification)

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

    # Route branches through evidence_store / END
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
    workflow.add_edge("cross_verification", END)

    return workflow.compile()
