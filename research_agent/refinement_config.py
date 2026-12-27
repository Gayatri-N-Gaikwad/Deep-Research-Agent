"""Configuration constants for the Stage 3 plan size, Stage 6b verifier and Stage 7 refinement loop.

Kept separate from research_agent/nodes/ so graph.py and callers can import
constants and recursion limits without circular imports.
"""

from typing import Optional

MIN_SUB_QUERIES: int = 2
MAX_SUB_QUERIES: int = 3
MAX_ITERATIONS: int = 1  # until live runs show that a second round helps
SINGLE_SOURCE_THRESHOLD: float = 0.5
MAX_REFINEMENT_QUERIES: int = 3
REFINEMENT_TIME_BUDGET_S: int = 90
RECURSION_LIMIT_MARGIN: int = 4
REVERIFY_NEW_PER_QUERY: int = 2
REVERIFY_PER_ORGANIZATION: int = 2
REVERIFY_HARD_MAX: int = 20
REVERIFY_BASE_MAX_ITEMS: int = 10
REFINEMENT_MIN_SEMANTIC_SCORE: float = 0.40
REFINEMENT_TOP_N_PER_QUERY: int = 3
REFINEMENT_MAX_PER_ORGANIZATION: int = 2

# Stage 6b verifier: prompt size, rate limits and fallback.
VERIFIER_MAX_ITEMS: int = 10
VERIFIER_CONTENT_MAX_CHARS: int = 1000
VERIFIER_MIN_CONTENT_CHARS: int = 200  # floor when the prompt budget shortens an item
VERIFIER_PROMPT_TOKEN_BUDGET: int = 5200  # whole input, estimated; leaves 1,300 of 6,500 for the output
VERIFIER_RATE_LIMIT_RETRIES: int = 3  # per verifier call, shared by both attempts
VERIFIER_RATE_LIMIT_MAX_WAIT_S: float = 20.0
VERIFIER_FALLBACK_PROVIDER: Optional[str] = "gemini"  # a PROVIDER_REGISTRY key, or None


def get_recursion_limit(max_iterations: Optional[int] = None) -> int:
    """Return the explicit LangGraph recursion_limit safety net.

    The deep path reaches the first sufficiency_check in 8 graph steps, and
    each refinement round adds 4 steps (refinement_planner -> refinement_search
    -> refinement_verification -> sufficiency_check). Synthesis adds one last
    step, which the margin covers. The margin also prevents
    premature termination on valid runs while still capping runaway loops.
    """
    effective_max = MAX_ITERATIONS if max_iterations is None else max_iterations
    return 8 + 4 * effective_max + RECURSION_LIMIT_MARGIN
