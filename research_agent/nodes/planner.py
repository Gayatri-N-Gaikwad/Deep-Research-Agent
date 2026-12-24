"""Planner and Query Decomposition node for the deep-research path."""

import logging
import os
import time
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from research_agent import refinement_config, run_cache
from research_agent.nodes.llm_providers import get_structured_llm_for_provider
from research_agent.state import ResearchState

load_dotenv()

logger = logging.getLogger(__name__)


class PlannerError(RuntimeError):
    """Raised when the planner node fails to generate a research plan after retrying."""
    pass


class _SubQueryCountError(ValueError):
    """Raised when a plan does not have the required number of usable sub-queries."""


class ResearchPlan(BaseModel):
    """Pydantic schema for structured output from the Planner LLM.

    Contains an overarching research plan and 2-3 decomposed sub-queries.
    """

    plan: str = Field(
        description="1-2 sentence high-level description of the research strategy."
    )
    sub_queries: list[str] = Field(
        description=(
            "2 to 3 focused, independently-searchable sub-questions that together "
            "thoroughly address the original query from distinct angles."
        )
    )


PLANNER_SYSTEM_PROMPT = """You are an expert research planner in a multi-stage research pipeline.
Your task is to analyze a complex research query and its previously extracted metadata (intent, entities, constraints) to construct a structured research plan and decompose the query into 2 to 3 focused, independently-searchable sub-queries.

DECOMPOSITION RULES:
1. Genuinely decompose the topic into distinct angles, sub-topics, entities, or aspects.
2. Sub-queries must NOT be mere paraphrases or restatements of the original query.
3. For comparative queries (e.g., "Compare X and Y"):
   - Formulate sub-queries addressing Entity X specifically, Entity Y specifically, and/or a direct comparative analysis between them.
4. For multi-aspect queries (e.g., questions involving causes, events, consequences, or multiple perspectives):
   - Formulate sub-queries addressing the distinct aspects (e.g., one sub-query on root causes/origins, one on core events/mechanisms, one on long-term consequences/outcomes).
5. Ensure exactly 2 or 3 sub-queries are generated. Each sub-query must be standalone and directly searchable by a downstream retrieval engine.
6. Formulate a concise 1-2 sentence overall research plan summarizing the strategy.
7. When the user's query names a broad source category (for example, automotive trackers, agencies, regulators, or think tanks) without naming specific organizations within that category, and the sub-queries compare sources in that category, include up to 3 concrete, well-known real organizations from that category in the relevant sub-query. Add organization names only, never figures or numeric estimates. These names are search hints only, never evidence. Use only organizations you are confident are real and well-known; if unsure, name none. Do not add organization hints when the query does not name a source category or already names specific organizations within that category.

CRITICAL RULES:
- Base the plan on the query, intent, entities, and constraints provided.
- DO NOT answer or synthesize the query itself. Only plan and decompose.
- Return structured output conforming strictly to the requested schema.
"""


def get_structured_llm(llm=None):
    """Instantiate structured output LLM for research planning.

    Uses Gemini (gemini-3.6-flash) by default, or wraps the provided llm if injected.

    Args:
        llm: Optional underlying chat model. If None, instantiates Gemini model via provider registry.

    Returns:
        A Runnable returning validated ResearchPlan instances.
    """
    if llm is not None:
        return llm.with_structured_output(ResearchPlan)

    return get_structured_llm_for_provider("gemini", ResearchPlan)


def _validated_sub_queries(sub_queries: list[str]) -> list[str]:
    """Strip sub-queries, drop blanks and duplicates, and require the configured count."""
    distinct: dict[str, str] = {}
    for sub_query in sub_queries:
        text = " ".join(sub_query.split())
        if text:
            distinct.setdefault(text.casefold(), text)
    low, high = refinement_config.MIN_SUB_QUERIES, refinement_config.MAX_SUB_QUERIES
    if not low <= len(distinct) <= high:
        raise _SubQueryCountError(
            f"Expected {low} to {high} distinct, non-empty sub-queries, got {len(distinct)}."
        )
    return list(distinct.values())


def planner(state: ResearchState, llm=None) -> ResearchState:
    """Decompose a deep research query into a research plan and 2-3 sub-queries.

    Reads raw_query, intent, entities, and constraints from state, invokes
    gemini-3.6-flash with structured output, and returns updated ResearchState
    with 'plan' and 'sub_queries' populated.

    Retries once on LLM failure, malformed output, or a sub-query count outside the
    configured bounds before raising PlannerError. Extra sub-queries are never cut.

    Args:
        state: The current ResearchState dictionary.
        llm: Optional custom or mocked LLM instance for testing.

    Returns:
        Updated ResearchState dictionary with 'plan' and 'sub_queries' set.

    Raises:
        ValueError: If 'raw_query' is missing or empty.
        PlannerError: If plan generation fails after 1 retry.
    """
    raw_query = state.get("raw_query")
    if not raw_query or not str(raw_query).strip():
        raise ValueError("ResearchState 'raw_query' must be a non-empty string.")

    cached = run_cache.load("plan", raw_query)
    if cached is not None:
        return {**state, **cached}

    intent = state.get("intent", "")
    entities = state.get("entities", [])
    constraints = state.get("constraints", [])

    context_str = (
        f"Raw Query: {raw_query}\n"
        f"Extracted Intent: {intent}\n"
        f"Extracted Entities: {entities}\n"
        f"Extracted Constraints: {constraints}"
    )

    messages = [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": f"Construct a research plan and decomposed sub-queries for the following query data:\n{context_str}"},
    ]

    structured_llm = get_structured_llm(llm=llm)

    last_error: Optional[Exception] = None
    correction: list[dict[str, str]] = []
    max_attempts = 2  # 1 initial attempt + 1 retry

    for attempt in range(max_attempts):
        attempt_num = attempt + 1
        logger.info(
            "Planner attempt %d/%d starting for query: %r",
            attempt_num,
            max_attempts,
            raw_query,
        )
        attempt_start = time.perf_counter()
        try:
            result = structured_llm.invoke([*messages, *correction])
            if isinstance(result, dict):
                result = ResearchPlan(**result)
            elif not isinstance(result, ResearchPlan):
                raise ValueError(f"Unexpected response format from structured LLM: {type(result)}")

            sub_queries = _validated_sub_queries(result.sub_queries)
            attempt_elapsed = time.perf_counter() - attempt_start
            logger.info(
                "Planner attempt %d/%d succeeded in %.3fs (sub_queries=%d).",
                attempt_num,
                max_attempts,
                attempt_elapsed,
                len(sub_queries),
            )
            planned = {"plan": result.plan, "sub_queries": sub_queries}
            run_cache.save("plan", raw_query, planned)
            return {**state, **planned}
        except Exception as exc:
            attempt_elapsed = time.perf_counter() - attempt_start
            last_error = exc
            if isinstance(exc, _SubQueryCountError):
                correction = [{"role": "user", "content": f"Your previous plan was rejected: {exc} Return a corrected plan."}]
            logger.exception(
                "Planner attempt %d/%d failed after %.3fs (%s): %s",
                attempt_num,
                max_attempts,
                attempt_elapsed,
                type(exc).__name__,
                exc,
            )

    raise PlannerError(
        f"Planner failed after 1 retry for query '{raw_query}'. Error: {last_error}"
    ) from last_error
