"""Configuration constants for the Stage 7 Sufficiency Gate and Refinement Loop.

Kept separate from research_agent/nodes/ so graph.py and callers can import
constants and recursion limits without circular imports.
"""

from typing import Optional

MAX_ITERATIONS: int = 2
SINGLE_SOURCE_THRESHOLD: float = 0.5
MAX_REFINEMENT_QUERIES: int = 3
REFINEMENT_TIME_BUDGET_S: int = 90
RECURSION_LIMIT_MARGIN: int = 4
REVERIFY_NEW_PER_QUERY: int = 2
REVERIFY_HARD_MAX: int = 20
REVERIFY_BASE_MAX_ITEMS: int = 10
REFINEMENT_MIN_SEMANTIC_SCORE: float = 0.40
REFINEMENT_TOP_N_PER_QUERY: int = 3


def get_recursion_limit(max_iterations: Optional[int] = None) -> int:
    """Return the explicit LangGraph recursion_limit safety net.

    The deep path reaches the first sufficiency_check in 8 graph steps, and
    each refinement round adds 4 steps (refinement_planner -> refinement_search
    -> refinement_verification -> sufficiency_check). A small margin prevents
    premature termination on valid runs while still capping runaway loops.
    """
    effective_max = MAX_ITERATIONS if max_iterations is None else max_iterations
    return 8 + 4 * effective_max + RECURSION_LIMIT_MARGIN
