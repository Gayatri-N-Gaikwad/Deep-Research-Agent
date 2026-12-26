"""Unit tests for the persistent interactive CLI session and model caching."""

import importlib
import io
import logging
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from research_agent.evidence_models import Claim, EvidenceItem, VerificationReport
from research_agent.refinement_models import (
    RefinementQuery,
    RefinementRecord,
    UnresolvedIssue,
)
from research_agent.graph import build_graph, get_graph_invoke_config
from research_agent.main import (
    _configure_cli_logging,
    _diff_claim_snapshots,
    _display_url,
    main,
    pretty_print_state,
    run_cli_session,
)

hybrid_retrieval_module = importlib.import_module("research_agent.nodes.hybrid_retrieval")
from research_agent.nodes.difficulty_router import DifficultyClassification
from research_agent.nodes.direct_answer import DirectAnswer
from research_agent.nodes.planner import PlannerError, ResearchPlan
from research_agent.nodes.query_understanding import QueryAnalysis
from research_agent.state import ResearchState, create_initial_state


class _MockRunnable:
    """Mock LangChain structured-output runnable dispatching by query."""

    def __init__(self, handler):
        self._handler = handler

    def invoke(self, messages, *args, **kwargs):
        user_content = messages[-1]["content"] if messages else ""
        return self._handler(user_content)


class _MockTavilyClient:
    """Mock Tavily search client returning deterministic per-query results."""

    def __init__(self, fail_on_substring: str | None = None):
        self.fail_on_substring = fail_on_substring
        self.queries_seen: list[str] = []

    def search(self, query: str, max_results: int = 5):
        self.queries_seen.append(query)
        if self.fail_on_substring and self.fail_on_substring in query:
            raise RuntimeError(f"Simulated Tavily outage for '{query}'")
        return {
            "results": [
                {
                    "url": f"https://example.com/{abs(hash(query))}/1",
                    "title": f"Source 1 for {query}",
                    "content": f"Detailed evidence 1 about {query}.",
                },
                {
                    "url": f"https://example.org/{abs(hash(query))}/2",
                    "title": f"Source 2 for {query}",
                    "content": f"Detailed evidence 2 about {query}.",
                },
            ]
        }


class _MockSentenceTransformer:
    """Mock SentenceTransformer tracking constructor and encode calls."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.encode_calls: list[object] = []

    def encode(self, texts, show_progress_bar: bool = False):
        self.encode_calls.append(texts)
        if isinstance(texts, str):
            return [1.0, 0.0, 0.0]
        return [[0.9, 0.1 * (idx + 1), 0.0] for idx, _ in enumerate(texts)]


def _make_mock_inputs(responses: list[str]):
    """Return an input_fn yielding predefined inputs sequentially."""
    iterator = iter(responses)

    def _input(_prompt: str = "") -> str:
        try:
            return next(iterator)
        except StopIteration as exc:
            raise EOFError("End of scripted inputs") from exc

    return _input


def _route_for_prompt(prompt_text: str) -> str:
    lower = prompt_text.lower()
    if "direct:" in lower or "2+2" in lower or "photosynthesis" in lower:
        return "direct"
    if "shallow:" in lower or "capital of france" in lower:
        return "shallow"
    return "deep"


def _build_mocked_pipeline_patches(tavily_client: _MockTavilyClient):
    """Build patch context managers for all LLM & search nodes without modifying graph logic."""

    def qu_handler(prompt_text: str) -> QueryAnalysis:
        route = _route_for_prompt(prompt_text)
        intent = "comparative" if route == "deep" else "factual"
        return QueryAnalysis(
            intent=intent,
            entities=["EntityA", "EntityB"] if route == "deep" else ["EntityA"],
            constraints=[],
        )

    def router_handler(prompt_text: str) -> DifficultyClassification:
        route = _route_for_prompt(prompt_text)
        return DifficultyClassification(
            difficulty=route,  # type: ignore[arg-type]
            reasoning=f"Routed to {route}",
        )

    def planner_handler(prompt_text: str) -> ResearchPlan:
        return ResearchPlan(
            plan=f"Plan for {prompt_text.splitlines()[0]}",
            sub_queries=[
                f"Subquery alpha for {prompt_text[-25:]}",
                f"Subquery beta for {prompt_text[-25:]}",
            ],
        )

    def direct_handler(prompt_text: str) -> DirectAnswer:
        return DirectAnswer(
            answer=f"Direct answer for {prompt_text}",
            confidence="high",
        )

    def cross_verification_handler(prompt_text: str) -> VerificationReport:
        sub_queries: list[str] = []
        in_sub_queries = False
        for line in prompt_text.splitlines():
            if line.strip() == "Sub-queries:":
                in_sub_queries = True
                continue
            if line.strip() == "Evidence Items:":
                break
            if in_sub_queries and line.strip():
                text = line.strip()
                if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
                    text = text[1:-1]
                sub_queries.append(text)
        claims = [
            Claim(
                claim="Verified finding from retrieved sources.",
                sub_query=sub_query,
                supporting_ids=["E1", "E2"],
                contradicting_ids=[],
                status="consistent",
                note="",
            )
            for sub_query in sub_queries
        ]
        return VerificationReport(
            claims=claims,
            conflicts=[],
            uncovered_sub_queries=[],
            overall_reliability="high",
            summary="Mocked verification report.",
        )

    return (
        patch(
            "research_agent.nodes.query_understanding.get_structured_llm",
            return_value=_MockRunnable(qu_handler),
        ),
        patch(
            "research_agent.nodes.difficulty_router.get_structured_llm",
            return_value=_MockRunnable(router_handler),
        ),
        patch(
            "research_agent.nodes.planner.get_structured_llm",
            return_value=_MockRunnable(planner_handler),
        ),
        patch(
            "research_agent.nodes.direct_answer.get_structured_llm",
            return_value=_MockRunnable(direct_handler),
        ),
        patch(
            "research_agent.nodes.search_tracks.get_tavily_client",
            return_value=tavily_client,
        ),
        patch(
            "research_agent.nodes.cross_verification.get_structured_llm",
            return_value=_MockRunnable(cross_verification_handler),
        ),
    )


def test_create_initial_state_initializes_all_query_fields_independently():
    """Verify create_initial_state sets every ResearchState key with fresh mutable containers."""
    expected_keys = set(ResearchState.__annotations__.keys())
    state_a = create_initial_state("First query")
    state_b = create_initial_state("Second query")

    assert set(state_a.keys()) == expected_keys
    assert state_a["raw_query"] == "First query"
    assert state_a["language"] == "en"
    assert state_a["intent"] == ""
    assert state_a["entities"] == []
    assert state_a["constraints"] == []
    assert state_a["difficulty"] is None
    assert state_a["plan"] is None
    assert state_a["sub_queries"] == []
    assert state_a["evidence"] == []
    assert state_a["ranked_evidence"] == []
    assert state_a["evidence_store"] == []
    assert state_a["verification_report"] is None
    assert state_a["reports_by_round"] == {}
    assert state_a["report_source_rounds"] == {}
    assert state_a["discarded_verification_report"] is None
    assert state_a["carried_conflicts"] == []
    assert state_a["llm_ratings_by_round"] == {}
    assert state_a["llm_reliability_rating"] is None
    assert state_a["logged_multi_domain_single_source_claims"] == []
    assert state_a["verification_report_caveat"] is None
    assert state_a["iteration_count"] == 0
    assert state_a["refinement_history"] == []
    assert state_a["refinement_queries_used"] == []
    assert state_a["refinement_plan"] == []
    assert state_a["last_new_evidence_ids"] == {}
    assert state_a["last_changed_count"] is None
    assert state_a["trigger_fingerprints"] == []
    assert state_a["loop_started_at"] is None
    assert state_a["round_timings"] == {}
    assert state_a["first_pass_timings"] == {}
    assert state_a["verification_warnings"] == []
    assert state_a["last_refinement_kept_items"] == []
    assert state_a["last_refinement_dropped_items"] == []
    assert state_a["last_claims_before"] == []
    assert state_a["direct_confidence"] is None
    assert state_a["stop_reason"] is None
    assert state_a["unresolved_issues"] == []
    assert state_a["answer"] is None
    assert state_a["final_answer"] is None

    # Mutating list/dict fields in state_a must not leak into state_b
    state_a["entities"].append("leaked")
    state_a["constraints"].append("leaked")
    state_a["sub_queries"].append("leaked")
    state_a["evidence"].append({"sub_query": "x", "source_url": "u", "title": "t", "content": "c", "track_id": 0})
    state_a["ranked_evidence"].append({"sub_query": "x", "source_url": "u", "title": "t", "content": "c", "track_id": 0, "bm25_score": 0.0, "bm25_rank": 1, "semantic_score": 0.0, "semantic_rank": 1, "rrf_score": 0.0, "rank": 1})
    state_a["refinement_history"].append(
        RefinementRecord(
            iteration=1,
            queries=["q"],
            triggers_addressed=["sq"],
            new_evidence_ids=["E1"],
            items_added=1,
            items_retagged=0,
            trigger_fingerprint="fp",
        )
    )
    state_a["refinement_queries_used"].append("leaked")
    state_a["refinement_plan"].append(
        RefinementQuery(
            query="q",
            trigger="uncovered",
            target="sq",
            target_sub_query="sq",
            strategy="reformulate",
            rationale="Fill gap.",
        )
    )
    state_a["last_new_evidence_ids"]["q"] = ["E1"]
    state_a["trigger_fingerprints"].append("fp")
    state_a["round_timings"]["planner"] = 1.23
    state_a["first_pass_timings"]["search"] = 0.12
    state_a["verification_warnings"].append("warning")
    state_a["last_refinement_kept_items"].append({"semantic_score": 0.8})
    state_a["last_refinement_dropped_items"].append({"semantic_score": 0.2})
    state_a["last_claims_before"].append({"claim": "snapshot"})
    state_a["reports_by_round"][0] = VerificationReport(
        claims=[], conflicts=[], uncovered_sub_queries=[],
        overall_reliability="high", summary="Best for first query.",
    )
    state_a["report_source_rounds"]["sq"] = 0
    state_a["discarded_verification_report"] = state_a["reports_by_round"][0]
    state_a["carried_conflicts"].append(
        UnresolvedIssue(type="contradicted", sub_query="sq", target="c", detail="from round 1")
    )
    state_a["llm_ratings_by_round"][0] = "high"
    state_a["llm_reliability_rating"] = "high"
    state_a["logged_multi_domain_single_source_claims"].append("sq|claim")
    state_a["verification_report_caveat"] = "Round 2 restored."
    state_a["unresolved_issues"].append(
        UnresolvedIssue(type="uncovered", sub_query="sq", target="sq", detail="Gap")
    )

    assert state_b["entities"] == []
    assert state_b["constraints"] == []
    assert state_b["sub_queries"] == []
    assert state_b["evidence"] == []
    assert state_b["ranked_evidence"] == []
    assert state_b["refinement_history"] == []
    assert state_b["refinement_queries_used"] == []
    assert state_b["refinement_plan"] == []
    assert state_b["last_new_evidence_ids"] == {}
    assert state_b["trigger_fingerprints"] == []
    assert state_b["round_timings"] == {}
    assert state_b["first_pass_timings"] == {}
    assert state_b["verification_warnings"] == []
    assert state_b["last_refinement_kept_items"] == []
    assert state_b["last_refinement_dropped_items"] == []
    assert state_b["last_claims_before"] == []
    assert state_b["reports_by_round"] == {}
    assert state_b["report_source_rounds"] == {}
    assert state_b["discarded_verification_report"] is None
    assert state_b["carried_conflicts"] == []
    assert state_b["llm_ratings_by_round"] == {}
    assert state_b["llm_reliability_rating"] is None
    assert state_b["logged_multi_domain_single_source_claims"] == []
    assert state_b["verification_report_caveat"] is None
    assert state_b["unresolved_issues"] == []


def test_cli_multiple_queries_separate_graph_invocations_and_exit(capsys):
    """Verify CLI runs multiple queries in one session, invokes graph per query, and exits."""
    mock_app = MagicMock()
    mock_app.invoke.side_effect = [
        {
            "raw_query": "What is 2+2?",
            "language": "en",
            "intent": "factual",
            "difficulty": "direct",
            "entities": ["2+2"],
            "constraints": [],
            "answer": "4",
            "evidence": [],
            "ranked_evidence": [],
        },
        {
            "raw_query": "Explain LangGraph architecture",
            "language": "en",
            "intent": "exploratory",
            "difficulty": "shallow",
            "entities": ["LangGraph"],
            "constraints": [],
            "evidence": [
                {
                    "sub_query": "Explain LangGraph architecture",
                    "source_url": "https://example.com/lg",
                    "title": "LangGraph Docs",
                    "content": "StateGraph workflow.",
                    "track_id": 0,
                }
            ],
            "ranked_evidence": [],
        },
    ]

    summary = run_cli_session(
        app=mock_app,
        input_fn=_make_mock_inputs(["  What is 2+2?  ", "Explain LangGraph architecture", "exit"]),
    )

    out = capsys.readouterr().out
    assert mock_app.invoke.call_count == 2
    assert mock_app.invoke.call_args_list[0].args[0]["raw_query"] == "What is 2+2?"
    assert mock_app.invoke.call_args_list[1].args[0]["raw_query"] == "Explain LangGraph architecture"
    assert mock_app.invoke.call_args_list[0].kwargs["config"] == get_graph_invoke_config()
    assert mock_app.invoke.call_args_list[1].kwargs["config"] == get_graph_invoke_config()
    assert summary["queries_processed"] == 2
    assert summary["queries_failed"] == 0
    assert "DEEP RESEARCH AGENT" in out
    assert "Route Selected: Direct" in out
    assert "Route Selected: Shallow" in out
    assert "Query Time:" in out
    assert "Goodbye!" in out


def test_cli_quit_and_empty_inputs_and_whitespace_stripping(capsys):
    """Verify empty/whitespace queries are rejected without exiting and 'quit' terminates."""
    mock_app = MagicMock()
    mock_app.invoke.return_value = {
        "raw_query": "What is RAG?",
        "language": "en",
        "intent": "factual",
        "difficulty": "direct",
        "entities": ["RAG"],
        "constraints": [],
        "answer": "Retrieval-Augmented Generation.",
        "evidence": [],
        "ranked_evidence": [],
    }

    summary = run_cli_session(
        app=mock_app,
        input_fn=_make_mock_inputs(["", "   \t  ", "   What is RAG?   ", "  QUIT  "]),
    )

    out = capsys.readouterr().out
    assert mock_app.invoke.call_count == 1
    assert mock_app.invoke.call_args.args[0]["raw_query"] == "What is RAG?"
    assert summary["queries_processed"] == 1
    assert "Query cannot be empty" in out
    assert "Shutting down Deep Research Agent." in out
    assert "Goodbye!" in out


def test_cli_handles_ctrl_c_gracefully(capsys):
    """Verify KeyboardInterrupt exits the persistent CLI cleanly without crashing."""
    mock_app = MagicMock()

    def ctrl_c_input(_prompt: str = "") -> str:
        raise KeyboardInterrupt()

    summary = run_cli_session(app=mock_app, input_fn=ctrl_c_input)

    out = capsys.readouterr().out
    assert mock_app.invoke.call_count == 0
    assert summary["queries_processed"] == 0
    assert "Shutting down Deep Research Agent." in out
    assert "Goodbye!" in out


def test_cli_query_failure_does_not_terminate_session(capsys):
    """Verify an exception on one query is reported and subsequent queries still execute."""
    mock_app = MagicMock()
    mock_app.invoke.side_effect = [
        RuntimeError("Simulated upstream LLM timeout"),
        {
            "raw_query": "Recovered query",
            "language": "en",
            "intent": "factual",
            "difficulty": "direct",
            "entities": [],
            "constraints": [],
            "answer": "Recovered answer.",
            "evidence": [],
            "ranked_evidence": [],
        },
    ]

    summary = run_cli_session(
        app=mock_app,
        input_fn=_make_mock_inputs(["Broken query", "Recovered query", "exit"]),
    )

    captured = capsys.readouterr()
    assert mock_app.invoke.call_count == 2
    assert summary["queries_processed"] == 1
    assert summary["queries_failed"] == 1
    assert "Pipeline Error" in captured.err
    assert "Simulated upstream LLM timeout" in captured.err
    assert "Recovered answer." in captured.out


def test_cli_lazy_loads_embedding_model_once_and_reuses_instance_across_deep_queries(
    capsys, caplog
):
    """Verify Direct/Shallow do not trigger model load, and multiple Deep queries reuse 1 instance."""
    orig_model = hybrid_retrieval_module._CACHED_EMBEDDING_MODEL
    orig_name = hybrid_retrieval_module._CACHED_MODEL_NAME
    hybrid_retrieval_module._CACHED_EMBEDDING_MODEL = None
    hybrid_retrieval_module._CACHED_MODEL_NAME = None

    created_instances: list[_MockSentenceTransformer] = []

    def st_factory(model_name: str):
        inst = _MockSentenceTransformer(model_name)
        created_instances.append(inst)
        return inst

    fake_st_module = types.SimpleNamespace(SentenceTransformer=st_factory)
    tavily_client = _MockTavilyClient()
    p1, p2, p3, p4, p5, p6 = _build_mocked_pipeline_patches(tavily_client)

    try:
        with caplog.at_level(logging.INFO, logger="research_agent.main"), patch.dict(
            sys.modules, {"sentence_transformers": fake_st_module}
        ), p1, p2, p3, p4, p5, p6:
            app = build_graph()
            summary = run_cli_session(
                app=app,
                input_fn=_make_mock_inputs([
                    "direct: What is 2+2?",
                    "shallow: What is the capital of France?",
                    "deep: Compare US and Japan policies",
                    "deep: Compare EU and China clean energy",
                    "exit",
                ]),
            )

        captured = capsys.readouterr().out

        # Direct and Shallow did not load the embedding model; Deep #1 loaded it once; Deep #2 reused it.
        assert len(created_instances) == 1
        assert hybrid_retrieval_module._CACHED_EMBEDDING_MODEL is created_instances[0]
        assert summary["queries_processed"] == 4
        assert summary["embedding_load_count"] == 1
        assert summary["embedding_cache_hits"] == 1
        assert summary["initial_model_load_seconds"] is not None

        # Each deep query encoded query + docs (2 encode calls per deep query => 4 total)
        assert len(created_instances[0].encode_calls) == 4

        # Verify CLI output shows all 3 routes, lazy-load behavior, reuse status, and ranked evidence
        assert "Route Selected: Direct" in captured
        assert "Route Selected: Shallow" in captured
        assert "Route Selected: Deep" in captured
        assert "Not loaded (deferred until first Deep query)" in captured
        assert "Loaded on first Deep query" in captured
        assert "Reused cached instance (0 reloads)" in captured
        assert "Ranked Evidence" in captured
        assert "Evidence Store" in captured

        # Verify timing logs were recorded
        log_text = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "Embedding model loaded" in log_text
        assert "Embedding model cache hit" in log_text
        assert "Query completed in" in log_text
    finally:
        hybrid_retrieval_module._CACHED_EMBEDDING_MODEL = orig_model
        hybrid_retrieval_module._CACHED_MODEL_NAME = orig_name


def test_cli_no_state_leakage_across_deep_direct_shallow_sequence(capsys):
    """Verify state from a Deep query never leaks into subsequent Direct or Shallow queries."""
    orig_model = hybrid_retrieval_module._CACHED_EMBEDDING_MODEL
    orig_name = hybrid_retrieval_module._CACHED_MODEL_NAME
    hybrid_retrieval_module._CACHED_EMBEDDING_MODEL = None
    hybrid_retrieval_module._CACHED_MODEL_NAME = None

    observed_states: list[dict] = []

    def st_factory(model_name: str):
        return _MockSentenceTransformer(model_name)

    fake_st_module = types.SimpleNamespace(SentenceTransformer=st_factory)
    tavily_client = _MockTavilyClient()
    p1, p2, p3, p4, p5, p6 = _build_mocked_pipeline_patches(tavily_client)

    try:
        with patch.dict(sys.modules, {"sentence_transformers": fake_st_module}), p1, p2, p3, p4, p5, p6:
            compiled = build_graph()

            class _SpyApp:
                def invoke(self, state, config=None):
                    result = compiled.invoke(state, config=config or get_graph_invoke_config())
                    observed_states.append(result)
                    return result

            summary = run_cli_session(
                app=_SpyApp(),
                input_fn=_make_mock_inputs([
                    "deep: Compare Python and Rust",
                    "direct: What is photosynthesis?",
                    "shallow: What is the capital of France?",
                    "quit",
                ]),
            )

        capsys.readouterr()
        assert summary["queries_processed"] == 3
        deep_state, direct_state, shallow_state = observed_states

        # Deep state populated plan, sub_queries, evidence, ranked_evidence; answer stays None
        assert deep_state["difficulty"] == "deep"
        assert deep_state["plan"] is not None
        assert len(deep_state["sub_queries"]) == 2
        assert len(deep_state["evidence"]) == 4
        assert len(deep_state["ranked_evidence"]) == 4
        assert len(deep_state["evidence_store"]) == 4
        assert deep_state["verification_report"] is not None
        assert deep_state["answer"] is None
        assert deep_state["direct_confidence"] is None
        assert deep_state["final_answer"] is not None

        # Direct state must NOT inherit deep's plan, sub_queries, evidence, ranked_evidence, or evidence_store
        assert direct_state["raw_query"] == "direct: What is photosynthesis?"
        assert direct_state["difficulty"] == "direct"
        assert direct_state["answer"] is not None
        assert direct_state["direct_confidence"] == "high"
        assert direct_state["final_answer"].route == "direct"
        assert direct_state["plan"] is None
        assert direct_state["sub_queries"] == []
        assert direct_state["evidence"] == []
        assert direct_state["ranked_evidence"] == []
        assert direct_state["evidence_store"] == []
        assert direct_state["verification_report"] is None
        assert direct_state["iteration_count"] == 0
        assert direct_state["refinement_history"] == []
        assert direct_state["refinement_queries_used"] == []
        assert direct_state["refinement_plan"] == []
        assert direct_state["last_new_evidence_ids"] == {}
        assert direct_state["last_changed_count"] is None
        assert direct_state["trigger_fingerprints"] == []
        assert direct_state["loop_started_at"] is None
        assert direct_state["round_timings"] == {}
        assert direct_state["stop_reason"] is None
        assert direct_state["unresolved_issues"] == []
        assert direct_state["discarded_verification_report"] is None
        assert direct_state["carried_conflicts"] == []
        assert direct_state["llm_ratings_by_round"] == {}

        # Shallow state must NOT inherit direct's answer or deep's plan/sub_queries/ranked_evidence
        assert shallow_state["raw_query"] == "shallow: What is the capital of France?"
        assert shallow_state["difficulty"] == "shallow"
        assert shallow_state["answer"] is None
        assert shallow_state["direct_confidence"] is None
        assert shallow_state["final_answer"].route == "shallow"
        assert shallow_state["plan"] is None
        assert shallow_state["sub_queries"] == []
        assert len(shallow_state["evidence"]) == 2
        assert all(item["track_id"] == 0 for item in shallow_state["evidence"])
        assert shallow_state["ranked_evidence"] == []
        assert len(shallow_state["evidence_store"]) == 2
        assert all(item.matched_sub_queries == [] for item in shallow_state["evidence_store"])
        assert shallow_state["verification_report"] is None
        assert shallow_state["iteration_count"] == 0
        assert shallow_state["refinement_history"] == []
        assert shallow_state["refinement_queries_used"] == []
        assert shallow_state["refinement_plan"] == []
        assert shallow_state["last_new_evidence_ids"] == {}
        assert shallow_state["last_changed_count"] is None
        assert shallow_state["trigger_fingerprints"] == []
        assert shallow_state["loop_started_at"] is None
        assert shallow_state["round_timings"] == {}
        assert shallow_state["stop_reason"] is None
        assert shallow_state["unresolved_issues"] == []
        assert shallow_state["discarded_verification_report"] is None
        assert shallow_state["carried_conflicts"] == []
        assert shallow_state["llm_ratings_by_round"] == {}
    finally:
        hybrid_retrieval_module._CACHED_EMBEDDING_MODEL = orig_model
        hybrid_retrieval_module._CACHED_MODEL_NAME = orig_name


def test_pretty_print_state_preserves_existing_sections_and_backward_compatibility(capsys):
    """Verify pretty_print_state supports 1-arg calls and preserves all original output sections."""
    state = {
        "raw_query": "Compare US and Japan",
        "language": "en",
        "intent": "comparative",
        "difficulty": "deep",
        "entities": ["US", "Japan"],
        "constraints": ["2026"],
        "plan": "Compare monetary and fiscal policies.",
        "sub_queries": ["US policy", "Japan policy"],
        "evidence": [
            {
                "sub_query": "US policy",
                "source_url": "https://example.com/us",
                "title": "US",
                "content": "US content",
                "track_id": 0,
            }
        ],
        "ranked_evidence": [
            {
                "sub_query": "US policy",
                "source_url": "https://example.com/us",
                "title": "US",
                "content": "US content",
                "track_id": 0,
                "bm25_score": 1.25,
                "bm25_rank": 1,
                "semantic_score": 0.91,
                "semantic_rank": 1,
                "rrf_score": 0.032787,
                "rank": 1,
            }
        ],
        "answer": None,
    }

    pretty_print_state(state)
    out = capsys.readouterr().out

    assert "Raw Query:      Compare US and Japan" in out
    assert "Route Selected: Deep" in out
    assert "Branch Reached: evidence_store" in out
    assert "STAGE 5" not in out
    assert "Entities (2):" in out
    assert "Constraints (1):" in out
    assert "Research Plan:" in out
    assert "Sub-queries (2):" in out
    assert "Evidence Collected (1 total items):" in out
    assert "Evidence Store (0 first pass + 0 refinement = 0):" in out
    assert "Sub-queries matched: 0 of 2" in out
    assert "Ranked Evidence (1 deduplicated items):" in out
    assert "#1 [-]" in out
    assert "1 ranked item(s) missing from the store" in out


def test_pretty_print_state_deep_displays_evidence_store_provenance_and_ranked_ids(capsys):
    """Verify deep pretty_print_state displays Evidence Store items, k-of-m, provenance, and E-IDs in Ranked Evidence."""
    long_sq = "What are the long-term fiscal and monetary policy trajectories of the United States in 2026?"
    state = {
        "raw_query": "Compare US and Japan",
        "language": "en",
        "intent": "comparative",
        "difficulty": "deep",
        "entities": ["US", "Japan"],
        "constraints": [],
        "plan": "Analyze US and Japan.",
        "sub_queries": [long_sq, "Japan policy", "Uncovered sub-query"],
        "evidence": [
            {"sub_query": long_sq, "source_url": "https://imf.org/report", "title": "IMF", "content": "c1", "track_id": 0},
            {"sub_query": "Japan policy", "source_url": "https://imf.org/report?utm_source=x", "title": "IMF", "content": "c2", "track_id": 1},
            {"sub_query": "Japan policy", "source_url": "https://boj.or.jp/notes", "title": "BOJ", "content": "c3", "track_id": 1},
        ],
        "ranked_evidence": [
            {
                "sub_query": long_sq,
                "source_url": "https://imf.org/report",
                "title": "IMF Report",
                "content": "c1",
                "track_id": 0,
                "bm25_score": 1.2,
                "bm25_rank": 1,
                "semantic_score": 0.9,
                "semantic_rank": 1,
                "rrf_score": 0.032787,
                "rank": 1,
            },
            {
                "sub_query": "Japan policy",
                "source_url": "https://boj.or.jp/notes",
                "title": "BOJ Notes",
                "content": "c3",
                "track_id": 1,
                "bm25_score": 0.8,
                "bm25_rank": 2,
                "semantic_score": 0.7,
                "semantic_rank": 2,
                "rrf_score": 0.03125,
                "rank": 2,
            },
        ],
        "evidence_store": [
            EvidenceItem(
                id="E1",
                url="https://imf.org/report",
                normalized_url="https://imf.org/report",
                domain="imf.org",
                title="IMF Report",
                content="c1",
                track_ids=[0, 1],
                matched_sub_queries=[long_sq, "Japan policy"],
                rrf_score=0.032787,
                batch_index=0,
                rank=1,
                retrieved_at="2026-01-01T00:00:00Z",
            ),
            EvidenceItem(
                id="E2",
                url="https://boj.or.jp/notes",
                normalized_url="https://boj.or.jp/notes",
                domain="boj.or.jp",
                title="BOJ Notes",
                content="c3",
                track_ids=[1],
                matched_sub_queries=["Japan policy"],
                rrf_score=0.03125,
                batch_index=0,
                rank=2,
                retrieved_at="2026-01-01T00:00:00Z",
            ),
        ],
        "answer": None,
    }

    pretty_print_state(state)
    out = capsys.readouterr().out

    assert "STAGE 5" not in out
    assert "Branch Reached: evidence_store" in out
    assert "Evidence Store (2 first pass + 0 refinement = 2):" in out
    assert "Sub-queries matched: 2 of 3" in out
    assert "E1 [imf.org] IMF Report (https://imf.org/report)" in out
    assert "E2 [boj.or.jp] BOJ Notes (https://boj.or.jp/notes)" in out
    assert "track_ids=[0, 1]" in out
    assert "..." in out
    assert long_sq not in out.split("Evidence Store")[1]  # shortened inside Evidence Store block
    assert "#1 [E1]" in out
    assert "#2 [E2]" in out
    assert "missing from the store" not in out


def test_pretty_print_state_shallow_displays_evidence_store_without_sub_query_summary(capsys):
    """Verify shallow pretty_print_state reports Branch Reached: evidence_store and omits Sub-queries matched."""
    state = {
        "raw_query": "What is the capital of France?",
        "language": "en",
        "intent": "factual",
        "difficulty": "shallow",
        "entities": ["France"],
        "constraints": [],
        "sub_queries": [],
        "evidence": [
            {
                "sub_query": "What is the capital of France?",
                "source_url": "https://www.example.com/paris",
                "title": "Paris Overview",
                "content": "Paris is the capital.",
                "track_id": 0,
            },
            {
                "sub_query": "What is the capital of France?",
                "source_url": "https://www.example.com/france",
                "title": "France Facts",
                "content": "Capital is Paris.",
                "track_id": 0,
            },
        ],
        "ranked_evidence": [],
        "evidence_store": [
            EvidenceItem(
                id="E1",
                url="https://www.example.com/paris",
                normalized_url="https://www.example.com/paris",
                domain="example.com",
                title="Paris Overview",
                content="Paris is the capital.",
                track_ids=[],
                matched_sub_queries=[],
                batch_index=0,
                rank=1,
                retrieved_at="2026-01-01T00:00:00Z",
            ),
            EvidenceItem(
                id="E2",
                url="https://www.example.com/france",
                normalized_url="https://www.example.com/france",
                domain="example.com",
                title="France Facts",
                content="Capital is Paris.",
                track_ids=[],
                matched_sub_queries=[],
                batch_index=0,
                rank=2,
                retrieved_at="2026-01-01T00:00:00Z",
            ),
        ],
        "answer": None,
    }

    pretty_print_state(state)
    out = capsys.readouterr().out

    assert "STAGE 5" not in out
    assert "Branch Reached: evidence_store" in out
    assert "Evidence Store (2 raw -> 2 kept):" in out
    assert "E1 [example.com] Paris Overview (https://www.example.com/paris)" in out
    assert "E2 [example.com] France Facts (https://www.example.com/france)" in out
    assert "Sub-queries matched" not in out
    assert "Ranked Evidence" not in out
    assert "Verification Report" not in out


def test_pretty_print_state_deep_displays_verification_report(capsys):
    """Verify deep pretty_print_state renders Verification Report after Ranked Evidence."""
    state = {
        "raw_query": "Compare EV sales",
        "language": "en",
        "intent": "comparative",
        "difficulty": "deep",
        "entities": ["EV"],
        "constraints": [],
        "sub_queries": ["EV sales 2024", "BYD share", "Germany wind"],
        "evidence": [
            {"sub_query": "EV sales 2024", "source_url": "https://a.com/1", "title": "A", "content": "c", "track_id": 0},
        ],
        "ranked_evidence": [
            {
                "sub_query": "EV sales 2024",
                "source_url": "https://a.com/1",
                "title": "A",
                "content": "c",
                "track_id": 0,
                "bm25_score": 1.0,
                "bm25_rank": 1,
                "semantic_score": 0.9,
                "semantic_rank": 1,
                "rrf_score": 0.032,
                "rank": 1,
            }
        ],
        "evidence_store": [
            EvidenceItem(
                id="E1",
                url="https://a.com/1",
                normalized_url="https://a.com/1",
                domain="a.com",
                title="A",
                content="c",
                track_ids=[0],
                matched_sub_queries=["EV sales 2024"],
                rrf_score=0.032,
                batch_index=0,
                rank=1,
                retrieved_at="2026-01-01T00:00:00Z",
            )
        ],
        "verification_report": VerificationReport(
            claims=[
                Claim(
                    claim="EV sales reached 17.1M.",
                    sub_query="EV sales 2024",
                    supporting_ids=["E1", "E4"],
                    contradicting_ids=["E2"],
                    status="contradicted",
                    note="Conflict between E1 and E2",
                ),
                Claim(
                    claim="BYD share was 21.4%.",
                    sub_query="BYD share",
                    supporting_ids=["E3"],
                    contradicting_ids=[],
                    status="single_source",
                    note="",
                ),
            ],
            conflicts=["E1 says 17.1M vs E2 says 14.2M"],
            uncovered_sub_queries=["Germany wind"],
            overall_reliability="low",
            summary="Mixed reliability.",
        ),
        "answer": None,
    }

    pretty_print_state(state)
    out = capsys.readouterr().out

    assert "Verification Report:" in out
    assert out.index("Ranked Evidence") < out.index("Verification Report:")
    assert "Overall Reliability: low" in out
    assert "[contradicted] EV sales reached 17.1M. (supporting: E1,E4 | contradicting: E2)" in out
    assert "       note: Conflict between E1 and E2" in out
    assert "[single_source] BYD share was 21.4%. (supporting: E3)" in out
    after_byd = out.split("[single_source] BYD share was 21.4%. (supporting: E3)")[1]
    assert "contradicting:" not in after_byd.splitlines()[0]
    assert "note:" not in after_byd.split("Conflicts")[0]
    assert "E1 says 17.1M vs E2 says 14.2M" in out
    assert "Germany wind" in out


def test_pretty_print_state_reports_ranked_items_missing_from_store(capsys):
    """Verify unmatched ranked_evidence items display [-] and report missing count."""
    state = {
        "raw_query": "Compare A and B",
        "language": "en",
        "intent": "comparative",
        "difficulty": "deep",
        "entities": ["A", "B"],
        "constraints": [],
        "sub_queries": ["A"],
        "evidence": [
            {"sub_query": "A", "source_url": "https://example.com/a", "title": "A", "content": "c", "track_id": 0},
        ],
        "ranked_evidence": [
            {
                "sub_query": "A",
                "source_url": "https://example.com/a",
                "title": "A",
                "content": "c",
                "track_id": 0,
                "bm25_score": 1.0,
                "bm25_rank": 1,
                "semantic_score": 0.9,
                "semantic_rank": 1,
                "rrf_score": 0.032,
                "rank": 1,
            },
            {
                "sub_query": "A",
                "source_url": "https://example.com/unmatched",
                "title": "Missing",
                "content": "c",
                "track_id": 0,
                "bm25_score": 0.5,
                "bm25_rank": 2,
                "semantic_score": 0.5,
                "semantic_rank": 2,
                "rrf_score": 0.031,
                "rank": 2,
            },
        ],
        "evidence_store": [
            EvidenceItem(
                id="E1",
                url="https://example.com/a",
                normalized_url="https://example.com/a",
                domain="example.com",
                title="A",
                content="c",
                track_ids=[0],
                matched_sub_queries=["A"],
                rrf_score=0.032,
                batch_index=0,
                rank=1,
                retrieved_at="2026-01-01T00:00:00Z",
            )
        ],
        "answer": None,
    }

    pretty_print_state(state)
    out = capsys.readouterr().out

    assert "#1 [E1]" in out
    assert "#2 [-]" in out
    assert "1 ranked item(s) missing from the store" in out


def test_main_invokes_session_when_env_keys_present(monkeypatch):
    """Verify main() validates API keys and delegates to run_cli_session()."""
    for key in ("GROQ_API_KEY", "NVIDIA_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.setenv(key, "dummy-key")

    pkg_logger = logging.getLogger("research_agent")
    orig_level = pkg_logger.level
    orig_handlers = list(pkg_logger.handlers)
    try:
        with patch("research_agent.main.load_dotenv") as mock_dotenv, patch(
            "research_agent.main.run_cli_session"
        ) as mock_run_session:
            main()

        mock_dotenv.assert_called_once()
        mock_run_session.assert_called_once()
    finally:
        pkg_logger.setLevel(orig_level)
        pkg_logger.handlers = orig_handlers


def test_configure_cli_logging_sets_package_logger_without_touching_root():
    """Verify _configure_cli_logging configures 'research_agent' at INFO and restores cleanly."""
    pkg_logger = logging.getLogger("research_agent")
    root_logger = logging.getLogger()

    orig_level = pkg_logger.level
    orig_handlers = list(pkg_logger.handlers)
    orig_propagate = pkg_logger.propagate
    orig_root_level = root_logger.level
    orig_root_handlers = list(root_logger.handlers)

    pkg_logger.handlers = []
    try:
        _configure_cli_logging()

        assert pkg_logger.level == logging.INFO
        assert pkg_logger.propagate is True
        assert len(pkg_logger.handlers) == 1
        assert pkg_logger.handlers[0].formatter._fmt == "[%(levelname)s] %(message)s"

        # Calling again does not attach duplicate handlers
        _configure_cli_logging()
        assert len(pkg_logger.handlers) == 1

        # Root logger is untouched
        assert root_logger.level == orig_root_level
        assert root_logger.handlers == orig_root_handlers
    finally:
        pkg_logger.setLevel(orig_level)
        pkg_logger.handlers = orig_handlers
        pkg_logger.propagate = orig_propagate


def test_pretty_print_state_deep_refinement_loop_ran(capsys):
    """Task F display: loop ran shows first-pass note and full Refinement block after Verification Report."""
    state = {
        **create_initial_state("Compare EV policies"),
        "intent": "comparative",
        "difficulty": "deep",
        "sub_queries": ["US EV policy", "EU EV policy"],
        "evidence": [
            {"sub_query": "US EV policy", "source_url": "https://a.com/1", "title": "A", "content": "c", "track_id": 0},
        ],
        "ranked_evidence": [
            {
                "sub_query": "US EV policy",
                "source_url": "https://a.com/1",
                "title": "A",
                "content": "c",
                "track_id": 0,
                "bm25_score": 1.0,
                "bm25_rank": 1,
                "semantic_score": 0.9,
                "semantic_rank": 1,
                "rrf_score": 0.032,
                "rank": 1,
            }
        ],
        "evidence_store": [
            EvidenceItem(
                id="E1",
                url="https://a.com/1",
                normalized_url="https://a.com/1",
                domain="a.com",
                title="A",
                content="c",
                track_ids=[0],
                matched_sub_queries=["US EV policy"],
                batch_index=0,
                rank=1,
                retrieved_at="2026-01-01T00:00:00Z",
            )
        ],
        "verification_report": VerificationReport(
            claims=[
                Claim(
                    claim="US EV subsidy is $7,500.",
                    sub_query="US EV policy",
                    supporting_ids=["E1"],
                    contradicting_ids=[],
                    status="single_source",
                    note="Only 1 source.",
                )
            ],
            conflicts=[],
            uncovered_sub_queries=[],
            overall_reliability="medium",
            summary="Verified.",
        ),
        "iteration_count": 1,
        "stop_reason": "budget_exhausted",
        "refinement_history": [
            RefinementRecord(
                iteration=1,
                queries=["EU EV subsidy 2026 official report"],
                triggers_addressed=["EU EV policy"],
                new_evidence_ids=["E2", "E3"],
                items_added=2,
                items_retagged=1,
                trigger_fingerprint="uncovered:eu ev policy",
                status_counts_before={"consistent": 0, "contradicted": 0, "single_source": 1},
                status_counts_after={"consistent": 1, "contradicted": 0, "single_source": 1},
                timings={"planner": 1.25, "search": 2.1, "reverification": 1.8},
                claims_before=[{"claim": "Old wording", "sub_query": "US EV policy", "status": "single_source", "cited_ids": ["E1"]}],
                claims_after=[
                    {"claim": "Reworded same claim", "sub_query": "US EV policy", "status": "consistent", "cited_ids": ["E1"]},
                    {"claim": "EU claim", "sub_query": "EU EV policy", "status": "single_source", "cited_ids": ["E2"]},
                ],
                shown_to_verifier_ids=["E1", "E2"],
                stability_pinned_ids=["E1"],
                new_evidence_pinned_ids=["E2"],
                open_issues_before=3,
                kept_items=[{"url": "https://b.com/" + "x" * 140, "semantic_score": 0.51}],
                dropped_items=[{"url": "https://c.com/1", "semantic_score": 0.22}],
                stop_reason=None,
            )
        ],
        "unresolved_issues": [
            UnresolvedIssue(
                type="single_source",
                sub_query="US EV policy",
                target="US EV subsidy is $7,500 in federal tax credits for qualifying North American assembled vehicles.",
                detail="Only 1 source.",
                evidence_ids=["E1"],
            )
        ],
    }

    pretty_print_state(state)
    out = capsys.readouterr().out

    assert "(Note: shows the first pass only)" in out
    assert out.index("Verification Report:") < out.index("Refinement:")
    assert "Stop Reason:          budget_exhausted" in out
    assert "Completed Iterations: 1" in out
    assert "Round 1: items_added=2, items_retagged=1" in out
    assert "EU EV subsidy 2026 official report" in out
    assert "before={'consistent': 0, 'contradicted': 0, 'single_source': 1} -> after={'consistent': 1, 'contradicted': 0, 'single_source': 1}" in out
    assert "planner=1.25, search=2.1, reverification=1.8" in out
    assert "Shown to verifier: E1, E2" in out
    assert "Stability pinned: E1" in out
    assert "New-evidence pinned: E2" in out
    assert "Open issues before: 3" in out
    assert "Claims added:" in out and "+ [EU EV policy] EU claim" in out
    assert "Claims reworded:" in out
    assert "Old wording -> Reworded same claim" in out
    assert "Claims dropped:" not in out
    kept_line = next(line for line in out.splitlines() if "Kept items:" in line)
    displayed_url = kept_line.split("Kept items: ", 1)[1].split(" (semantic_score", 1)[0]
    assert len(displayed_url) == 110
    assert "Dropped items: https://c.com/1 (semantic_score=0.220)" in out
    assert "Unresolved Issues (1):" in out
    assert "[single_source] sub_query=US EV policy | target=US EV subsidy is $7,500 in federal tax cre..." in out


def test_claim_diff_normalizes_whitespace_case_and_percent_spacing_and_pairs_rewording():
    exact = _diff_claim_snapshots(
        [{"claim": "EV adoption is 17 % higher", "sub_query": " US EV  policy ", "cited_ids": ["E2", "E1"]}],
        [{"claim": "ev adoption IS 17% HIGHER", "sub_query": "us ev policy", "cited_ids": ["E1", "E2"]}],
    )
    assert exact == {"added": [], "dropped": [], "reworded": []}

    reworded = _diff_claim_snapshots(
        [{"claim": "Old phrasing", "sub_query": "sq1", "cited_ids": ["E2", "E1"]}],
        [{"claim": "New phrasing", "sub_query": "SQ1", "cited_ids": ["E1", "E2"]}],
    )
    assert reworded["added"] == [] and reworded["dropped"] == []
    assert reworded["reworded"] == [(
        {"claim": "Old phrasing", "sub_query": "sq1", "cited_ids": ["E2", "E1"]},
        {"claim": "New phrasing", "sub_query": "SQ1", "cited_ids": ["E1", "E2"]},
    )]
    assert len(_display_url("https://example.com/" + "a" * 140)) == 110


def test_pretty_print_marks_dropped_contradicted_claim_as_unresolved(capsys):
    state = {
        **create_initial_state("Deep question"),
        "difficulty": "deep",
        "sub_queries": ["sq1"],
        "verification_report": VerificationReport(
            claims=[], conflicts=[], uncovered_sub_queries=["sq1"],
            overall_reliability="low", summary="Open.",
        ),
        "stop_reason": "no_progress",
        "iteration_count": 1,
        "refinement_history": [RefinementRecord(
            iteration=1, items_added=0, items_retagged=0, trigger_fingerprint="x",
            claims_before=[{"claim": "Contested", "sub_query": "sq1", "status": "contradicted", "cited_ids": ["E1", "E2"]}],
            claims_after=[],
        )],
    }
    pretty_print_state(state)
    assert "dropped, not resolved" in capsys.readouterr().out


def test_pretty_print_state_deep_refinement_loop_never_ran(capsys):
    """Task F display: stopped at first gate with 'sufficient' prints one line stating loop did not run."""
    state = {
        **create_initial_state("Compare US and Japan"),
        "intent": "comparative",
        "difficulty": "deep",
        "sub_queries": ["US policy", "Japan policy"],
        "verification_report": VerificationReport(
            claims=[],
            conflicts=[],
            uncovered_sub_queries=[],
            overall_reliability="high",
            summary="Clean.",
        ),
        "iteration_count": 0,
        "stop_reason": "sufficient",
        "refinement_history": [],
        "unresolved_issues": [],
    }

    pretty_print_state(state)
    out = capsys.readouterr().out

    assert "Refinement:" in out
    assert "Stop Reason:          sufficient" in out
    assert "Completed Iterations: 0" in out
    assert "Loop did not run (stopped at first sufficiency gate: sufficient)." in out
    assert "Unresolved Issues (0):" in out


def test_pretty_print_state_deep_refinement_failure_stop_and_direct_unchanged(capsys):
    """Task F display: failure stop prints failure reason & issues; direct path prints no Refinement block."""
    failed_state = {
        **create_initial_state("Compare X and Y"),
        "intent": "comparative",
        "difficulty": "deep",
        "sub_queries": ["X", "Y"],
        "verification_report": VerificationReport(
            claims=[],
            conflicts=[],
            uncovered_sub_queries=["Y"],
            overall_reliability="low",
            summary="Gap.",
        ),
        "iteration_count": 0,
        "stop_reason": "planner_failed",
        "refinement_history": [],
        "unresolved_issues": [
            UnresolvedIssue(type="uncovered", sub_query="Y", target="Y", detail="Uncovered sub-query.", evidence_ids=[])
        ],
    }

    pretty_print_state(failed_state)
    out_failed = capsys.readouterr().out
    assert "Stop Reason:          planner_failed" in out_failed
    assert "Loop did not run" not in out_failed
    assert "[uncovered] sub_query=Y | target=Y" in out_failed

    direct_state = {
        **create_initial_state("What is 2+2?"),
        "intent": "factual",
        "difficulty": "direct",
        "answer": "4",
    }
    pretty_print_state(direct_state)
    out_direct = capsys.readouterr().out
    assert "Refinement:" not in out_direct
    assert "first pass only" not in out_direct


def test_shallow_and_direct_output_omit_deep_only_sections_and_provider_uses_config(capsys):
    """Shallow/direct output keeps its sections while configured provider models are shown dynamically."""
    from research_agent.nodes.llm_providers import PROVIDER_REGISTRY

    for state in (
        {**create_initial_state("Paris?"), "difficulty": "shallow"},
        {**create_initial_state("2+2?"), "difficulty": "direct", "answer": "4"},
    ):
        pretty_print_state(state)
        output = capsys.readouterr().out
        assert "First-Pass Timings" not in output
        assert "Evidence Store (0 first pass +" not in output
        assert "Refinement:" not in output
        assert f"Difficulty Router:   nvidia_nim ({PROVIDER_REGISTRY['nvidia_nim'].default_model})" in output


def test_deep_cli_shows_first_pass_timings_warnings_and_terminal_branch(capsys):
    """Deep output identifies END, reports timings, and surfaces verifier diagnostic codes."""
    state = {
        **create_initial_state("Compare A and B"),
        "difficulty": "deep",
        "verification_report": VerificationReport(
            claims=[Claim(
                claim="IEA estimates a value.", sub_query="IEA estimate",
                supporting_ids=["E1"], status="single_source", note="",
                primary_item_id="E1", source_kind="primary",
            )], conflicts=["Source figures differ"], uncovered_sub_queries=[],
            overall_reliability="low", summary="Mixed.",
        ),
        "report_source_rounds": {"IEA estimate": 1},
        "llm_reliability_rating": "high",
        "stop_reason": "no_progress",
        "refinement_history": [RefinementRecord(
            iteration=1, queries=["check IEA"], triggers_addressed=["IEA estimate"],
            new_evidence_ids=["E2"], items_added=1, items_retagged=0,
            trigger_fingerprint="fp", llm_rating="medium", final_rating="low",
        )],
        "first_pass_timings": {"search": 1.2, "verification": 2.3},
        "verification_warnings": ["conflicts_without_contradicted_claims"],
        "verification_report_caveat": "Final report combines claims from rounds 0, 1.",
    }
    pretty_print_state(state)
    output = capsys.readouterr().out
    assert "Branch Reached: END" in output
    assert "First-Pass Timings (s): search=1.2, verification=2.3" in output
    assert "conflicts_without_contradicted_claims" in output
    assert "Report Caveat: Final report combines claims from rounds 0, 1." in output
    assert "Claims from round 1: IEA estimate" in output
    assert "Reliability: high -> low" in output
    assert "[single_source] [primary] IEA estimates a value." in output
    assert "Reliability: medium -> low" in output


def test_main_prints_non_cp1252_titles_after_configuring_utf8(monkeypatch):
    """A Hindi title crashes cp1252 output, but prints intact once main() configures UTF-8."""
    title = "\u092d\u093e\u0930\u0924"
    state = {
        **create_initial_state("India"),
        "difficulty": "shallow",
        "evidence_store": [{"id": "E1", "title": title, "url": "https://a.com", "domain": "a.com"}],
    }
    stdout_bytes = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(stdout_bytes, encoding="cp1252"))
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    with pytest.raises(UnicodeEncodeError):
        pretty_print_state(state)

    for key in ("GROQ_API_KEY", "NVIDIA_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.setenv(key, "dummy-key")
    with patch("research_agent.main.load_dotenv"), patch(
        "research_agent.main._configure_cli_logging"
    ), patch("research_agent.main.run_cli_session", side_effect=lambda: pretty_print_state(state)):
        main()

    sys.stdout.flush()
    assert title in stdout_bytes.getvalue().decode("utf-8")
    assert sys.stderr.encoding == "utf-8"
    assert sys.stdout.errors == sys.stderr.errors == "replace"


def test_cli_summary_print_error_logs_warning_and_returns_to_prompt(caplog):
    """A summary printing failure is logged and the session still accepts the next query."""
    app = MagicMock()
    app.invoke.return_value = {**create_initial_state("q"), "difficulty": "direct", "answer": "a"}

    with patch(
        "research_agent.main.pretty_print_state", side_effect=[OSError("print broke"), None]
    ) as printer, caplog.at_level(logging.WARNING, logger="research_agent.main"):
        summary = run_cli_session(app=app, input_fn=_make_mock_inputs(["first", "second", "exit"]))

    assert printer.call_count == 2
    assert summary["queries_processed"] == 2
    assert summary["queries_failed"] == 0
    assert "Could not print the query summary (OSError): print broke" in caplog.text


@pytest.mark.parametrize(
    ("after_claims", "expected"),
    [
        ([], "dropped, not resolved: contradiction not re-verified"),
        ([{"claim": "New", "sub_query": "SQ1", "status": "consistent", "cited_ids": ["E3", "E4"]}],
         "dropped, resolved"),
        ([{"claim": "New", "sub_query": "sq1", "status": "contradicted", "cited_ids": ["E3", "E4"]}],
         "dropped, sub-query still contradicted"),
    ],
)
def test_cli_dropped_contradiction_label_uses_sub_query_level(capsys, after_claims, expected):
    """The per-round label follows the gate's rule: resolution is decided per sub-query."""
    pretty_print_state({
        **create_initial_state("Q"),
        "difficulty": "deep",
        "stop_reason": "budget_exhausted",
        "refinement_history": [RefinementRecord(
            iteration=1, items_added=0, items_retagged=0, trigger_fingerprint="x",
            claims_before=[{"claim": "Old", "sub_query": "sq1", "status": "contradicted", "cited_ids": ["E1", "E2"]}],
            claims_after=after_claims,
        )],
    })
    assert f"[{expected}]" in capsys.readouterr().out


def test_cli_labels_carried_contradiction_as_not_reverified(capsys):
    pretty_print_state({
        **create_initial_state("Q"),
        "difficulty": "deep",
        "stop_reason": "budget_exhausted",
        "unresolved_issues": [UnresolvedIssue(
            type="contradicted", sub_query="sq1", target="Old", detail="contradiction not re-verified",
        )],
    })
    assert "[contradiction not re-verified] sub_query=sq1" in capsys.readouterr().out


def test_cli_shows_carried_conflicts_and_discarded_report(capsys):
    carried = UnresolvedIssue(
        type="contradicted", sub_query="sq1", target="New conflict",
        detail="from round 1, not in the final report", evidence_ids=["E3", "E4"],
    )
    pretty_print_state({
        **create_initial_state("Q"),
        "difficulty": "deep",
        "sub_queries": ["sq1", "sq2"],
        "stop_reason": "no_progress",
        "iteration_count": 1,
        "refinement_history": [RefinementRecord(
            iteration=1, items_added=1, items_retagged=0, trigger_fingerprint="fp",
        )],
        "unresolved_issues": [carried],
        "carried_conflicts": [carried],
        "llm_ratings_by_round": {0: "medium", 1: "high"},
        "discarded_verification_report": VerificationReport(
            claims=[Claim(claim="New conflict", sub_query="sq1", supporting_ids=["E3"],
                          contradicting_ids=["E4"], status="contradicted", note="3 vs 4")],
            conflicts=[], uncovered_sub_queries=["sq2"], overall_reliability="low", summary="s",
        ),
    })
    out = capsys.readouterr().out
    assert "Carried Conflicts (1):" in out
    assert "sub_query=sq1 | target=New conflict | note: from round 1, not in the final report" in out
    discarded = out.split("Discarded Report (round 1):")[1]
    assert "Overall Reliability: low" in discarded
    assert "Reliability: high -> low" in discarded
    assert "[contradicted] New conflict (supporting: E3 | contradicting: E4)" in discarded
    assert "Uncovered Sub-queries (1):\n       - sq2" in discarded


def test_cli_planner_error_shows_clear_message_and_returns_to_prompt(capsys):
    mock_app = MagicMock()
    mock_app.invoke.side_effect = [
        PlannerError("Planner failed after 1 retry"),
        {**create_initial_state("Next"), "difficulty": "direct", "answer": "Recovered."},
    ]
    summary = run_cli_session(app=mock_app, input_fn=_make_mock_inputs(["Bad", "Next", "exit"]))
    captured = capsys.readouterr()
    assert "Planning Error" in captured.err
    assert "Planner failed after 1 retry" in captured.err
    assert "No research was run" in captured.err
    assert "Recovered." in captured.out
    assert (summary["queries_failed"], summary["queries_processed"]) == (1, 1)


def test_cli_shows_organization_pins(capsys):
    pretty_print_state({
        **create_initial_state("Q"),
        "difficulty": "deep",
        "stop_reason": "budget_exhausted",
        "refinement_history": [RefinementRecord(
            iteration=1, items_added=0, items_retagged=0, trigger_fingerprint="x",
            organization_pinned_ids=["E4", "E5"],
        )],
    })
    assert "Organization pinned: E4, E5" in capsys.readouterr().out


def test_cli_shows_reason_for_dropped_items_without_a_score(capsys):
    pretty_print_state({
        **create_initial_state("Q"),
        "difficulty": "deep",
        "stop_reason": "no_new_evidence",
        "refinement_history": [RefinementRecord(
            iteration=1, items_added=0, items_retagged=0, trigger_fingerprint="x",
            dropped_items=[
                {"url": "https://a.com/tag/ev", "semantic_score": None, "disposition": "listing_page"},
                {"url": "https://b.com/x", "semantic_score": 0.2, "disposition": "below_semantic_threshold"},
            ],
        )],
    })
    out = capsys.readouterr().out
    assert "https://a.com/tag/ev (listing_page); https://b.com/x (semantic_score=0.200)" in out


def test_cli_labels_secondary_claims(capsys):
    pretty_print_state({
        **create_initial_state("Q"),
        "difficulty": "deep",
        "verification_report": VerificationReport(
            claims=[Claim(claim="JATO reports sales", sub_query="sq", supporting_ids=["E1"],
                          status="single_source", note="", source_kind="secondary")],
            conflicts=[], uncovered_sub_queries=[], overall_reliability="medium", summary="s",
        ),
    })
    assert "[single_source] [secondary] JATO reports sales" in capsys.readouterr().out


def test_cli_shows_carried_conflicts_when_the_latest_round_was_fully_used(capsys):
    carried = UnresolvedIssue(
        type="contradicted", sub_query="sq1", target="Old", detail="contradiction not re-verified",
    )
    pretty_print_state({
        **create_initial_state("Q"), "difficulty": "deep", "stop_reason": "budget_exhausted",
        "unresolved_issues": [carried], "carried_conflicts": [carried],
    })
    out = capsys.readouterr().out
    assert "Carried Conflicts (1):" in out
    assert "Discarded Report" not in out
