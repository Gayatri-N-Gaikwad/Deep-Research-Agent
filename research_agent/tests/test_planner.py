"""Fast unit tests for planner node using mocked LLM responses."""

import pytest

from research_agent.nodes.planner import (
    PLANNER_SYSTEM_PROMPT,
    PlannerError,
    ResearchPlan,
    planner,
)
from research_agent.state import ResearchState


class MockLLMWrapper:
    """Mock LLM returning a pre-defined ResearchPlan instance for offline unit tests."""

    def __init__(self, response: ResearchPlan):
        self.response = response

    def with_structured_output(self, schema):
        class MockRunnable:
            def __init__(self, response):
                self.response = response

            def invoke(self, messages):
                return self.response

        return MockRunnable(self.response)


def test_planner_prompt_has_guarded_source_organization_hints():
    """Stage 3 prompt asks for limited, category-specific organization search hints only."""
    prompt = PLANNER_SYSTEM_PROMPT.lower()
    assert "automotive trackers" in prompt
    assert "agencies" in prompt and "regulators" in prompt and "think tanks" in prompt
    assert "up to 3" in prompt
    assert "well-known real organizations" in prompt
    assert "if unsure, name none" in prompt
    assert "search hints only, never evidence" in prompt
    assert "organization names only, never figures or numeric estimates" in prompt
    assert "without naming specific organizations within that category" in prompt
    assert "do not add organization hints" in prompt


def test_comparative_query_decomposition_mocked():
    """Mocked unit test: comparative query decomposes into plan and distinct sub-queries."""
    mock_plan = ResearchPlan(
        plan="Analyze the fiscal, monetary, and regulatory frameworks of the US and Japan, evaluating structural differences and macroeconomic outcomes.",
        sub_queries=[
            "What are the core fiscal and monetary policies of the United States, including interest rate policy and government spending?",
            "What are the key features of Japan's economic policies, including Abenomics and Bank of Japan monetary interventions?",
            "How do the economic outcomes and debt dynamics of the United States and Japan directly compare?",
        ],
    )
    llm = MockLLMWrapper(mock_plan)
    state: ResearchState = {
        "raw_query": "Compare the economic policies of the United States and Japan",
        "intent": "comparative",
        "entities": ["United States", "Japan", "economic policies"],
        "constraints": [],
        "difficulty": "deep",
    }
    result = planner(state, llm=llm)

    # Assert plan is non-empty
    assert result["plan"]
    assert len(result["plan"].strip()) > 0

    # Assert 2-3 sub-queries returned
    assert 2 <= len(result["sub_queries"]) <= 3

    # Assert decomposition addresses both entities specifically
    all_sub_queries_text = " ".join(result["sub_queries"])
    assert "United States" in all_sub_queries_text
    assert "Japan" in all_sub_queries_text

    # Assert original state fields are preserved
    assert result["raw_query"] == state["raw_query"]
    assert result["difficulty"] == "deep"


def test_multi_aspect_query_decomposition_mocked():
    """Mocked unit test: multi-aspect query decomposes into distinct sub-facets."""
    mock_plan = ResearchPlan(
        plan="Examine the origins, peak systemic events, and long-term regulatory and economic aftermath of the 2008 financial collapse.",
        sub_queries=[
            "What were the primary root causes and subprime mortgage market triggers of the 2008 financial crisis?",
            "What were the pivotal events during the height of the 2008 crisis, including the Lehman Brothers bankruptcy and emergency bailouts?",
            "What were the major long-term global economic consequences and regulatory reforms following the 2008 crisis?",
        ],
    )
    llm = MockLLMWrapper(mock_plan)
    state: ResearchState = {
        "raw_query": "What were the causes, key events, and consequences of the 2008 financial crisis?",
        "intent": "exploratory",
        "entities": ["2008 financial crisis", "causes", "key events", "consequences"],
        "constraints": [],
        "difficulty": "deep",
    }
    result = planner(state, llm=llm)

    # Assert plan is non-empty
    assert result["plan"]

    # Assert 2-3 distinct sub-queries
    assert 2 <= len(result["sub_queries"]) <= 3

    # Assert each aspect is uniquely represented (not identical restatements)
    sub_q = result["sub_queries"]
    assert any("causes" in sq.lower() or "triggers" in sq.lower() for sq in sub_q)
    assert any("events" in sq.lower() or "lehman" in sq.lower() for sq in sub_q)
    assert any("consequences" in sq.lower() or "reforms" in sq.lower() for sq in sub_q)
    assert len(set(sub_q)) == len(sub_q)  # All sub-queries are distinct


def test_empty_query_raises_value_error():
    """Verify ValueError is raised if raw_query is empty or whitespace."""
    with pytest.raises(ValueError):
        planner({"raw_query": ""})

    with pytest.raises(ValueError):
        planner({"raw_query": "   "})


def test_retry_once_and_raise_planner_error():
    """Verify that node retries once before raising PlannerError on repeated failure."""
    class FailingRunnable:
        def __init__(self):
            self.call_count = 0

        def invoke(self, messages):
            self.call_count += 1
            raise RuntimeError(f"Simulated LLM error on attempt {self.call_count}")

    runnable = FailingRunnable()

    class FailingLLM:
        def with_structured_output(self, schema):
            return runnable

    failing_llm = FailingLLM()
    state: ResearchState = {
        "raw_query": "Test planner error handling",
        "intent": "comparative",
        "entities": [],
        "constraints": [],
        "difficulty": "deep",
    }

    with pytest.raises(PlannerError) as exc_info:
        planner(state, llm=failing_llm)

    assert runnable.call_count == 2
    assert "Planner failed after 1 retry" in str(exc_info.value)


class _SequencePlannerLLM:
    """Return each plan in turn and record the messages of every call."""

    def __init__(self, *sub_query_lists):
        self.plans = [ResearchPlan(plan="Plan.", sub_queries=sqs) for sqs in sub_query_lists]
        self.calls = []

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return self.plans.pop(0)


INVALID_SUB_QUERY_LISTS = [
    pytest.param([], id="empty"),
    pytest.param(["only one"], id="one"),
    pytest.param(["a", "b", "c", "d"], id="four"),
    pytest.param(["Same query", "  same   QUERY "], id="duplicates"),
    pytest.param(["a", "", "   "], id="blanks"),
]


@pytest.mark.parametrize("invalid", INVALID_SUB_QUERY_LISTS)
def test_invalid_sub_query_count_retries_once_with_correction(invalid):
    llm = _SequencePlannerLLM(invalid, [" first ", "second"])
    result = planner({"raw_query": "Q"}, llm=llm)
    assert result["sub_queries"] == ["first", "second"]
    assert len(llm.calls) == 2
    assert "2 to 3 distinct, non-empty sub-queries" in llm.calls[1][-1]["content"]
    assert len(llm.calls[1]) == len(llm.calls[0]) + 1


@pytest.mark.parametrize("invalid", INVALID_SUB_QUERY_LISTS)
def test_invalid_sub_query_count_twice_raises_planner_error(invalid):
    llm = _SequencePlannerLLM(invalid, invalid)
    with pytest.raises(PlannerError, match="2 to 3 distinct"):
        planner({"raw_query": "Q"}, llm=llm)
    assert len(llm.calls) == 2


def test_sub_query_bounds_are_config_constants(monkeypatch):
    from research_agent import refinement_config

    assert (refinement_config.MIN_SUB_QUERIES, refinement_config.MAX_SUB_QUERIES) == (2, 3)
    monkeypatch.setattr(refinement_config, "MAX_SUB_QUERIES", 4)
    llm = _SequencePlannerLLM(["a", "b", "c", "d"])
    assert len(planner({"raw_query": "Q"}, llm=llm)["sub_queries"]) == 4
