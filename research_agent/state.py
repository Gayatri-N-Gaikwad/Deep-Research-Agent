"""Shared state schema for the research agent pipeline."""

from typing import Literal, NotRequired, Optional, TypedDict

from research_agent.answer_models import FinalAnswer
from research_agent.evidence_models import (
    EvidenceItem as StoreEvidenceItem,
    VerificationReport,
)
from research_agent.refinement_models import (
    RefinementQuery,
    RefinementRecord,
    UnresolvedIssue,
)

QueryIntent = Literal["factual", "comparative", "exploratory", "procedural"]
Difficulty = Literal["shallow", "direct", "deep"]


class EvidenceItem(TypedDict):
    """Raw evidence item retrieved from a search track.

    Attributes:
        sub_query: The specific sub-query that produced this search result.
        source_url: The URL of the source page.
        title: The title of the search result.
        content: The text snippet or summary from the search result.
        track_id: The index of the sub-query track (0-indexed).
        published_date: Publication date, present only when the search result gives one.
    """

    sub_query: str
    source_url: str
    title: str
    content: str
    track_id: int
    published_date: NotRequired[str]


class RankedEvidenceItem(EvidenceItem):
    """Ranked and scored evidence item produced by hybrid retrieval (Stage 5 deep path).

    Inherits all fields from EvidenceItem:
        sub_query: str
        source_url: str
        title: str
        content: str
        track_id: int

    Additional Hybrid Retrieval Attributes:
        bm25_score: float      # Raw BM25Okapi lexical score
        bm25_rank: int         # 1-indexed lexical rank
        semantic_score: float  # Cosine similarity score [-1.0, 1.0]
        semantic_rank: int     # 1-indexed semantic rank
        rrf_score: float       # Reciprocal Rank Fusion score (k=60)
        rank: int              # Final 1-indexed fused rank (1 is top rank)
    """

    bm25_score: float
    bm25_rank: int
    semantic_score: float
    semantic_rank: int
    rrf_score: float
    rank: int


class ResearchState(TypedDict, total=False):
    """Shared state schema across all nodes in the research pipeline.

    Attributes:
        raw_query: The user's original query string.
        language: Language code for research, hardcoded to 'en' in Stage 1.
        intent: Classification of the query intent ('factual', 'comparative', 'exploratory', 'procedural').
        entities: Extracted key entities, subjects, and topics.
        constraints: Explicit constraints extracted from query (time range, length/format, scope).
        difficulty: Research difficulty tier ('shallow', 'direct', 'deep') set by router node (Stage 2).
        plan: A short natural-language research plan for deep queries (Stage 3).
        sub_queries: Concrete decomposed sub-queries for parallel research (Stage 3).
        evidence: Raw evidence items collected from search tracks (Stage 4).
        ranked_evidence: Deduplicated, dual-signal ranked evidence list (Stage 5 Hybrid Retrieval).
        evidence_store: Normalized, deduplicated EvidenceItem records with stable IDs (Stage 6a).
        verification_report: Cross-verification report produced on deep path (Stage 6b).
        reports_by_round: Each round's own verification report, by round (0 = first pass); the gate
            merges them per sub-query into verification_report (Stage 7).
        report_source_rounds: Round whose claims verification_report uses, by covered sub-query.
        discarded_verification_report: Latest round's report, kept when not all of its claims were used.
        carried_conflicts: Open contradictions from other rounds that verification_report does not list.
        verification_report_caveat: Explanation when the final report is not simply the latest round's.
        llm_ratings_by_round: Raw verifier rating of every report the gate evaluated, by round (0 = first pass).
        llm_reliability_rating: Raw verifier rating; after the gate, the lowest of the rounds used.
        logged_multi_domain_single_source_claims: Claim keys already logged in this query.
        iteration_count: Multi-hop reasoning iteration counter.
        refinement_history: Audit records for completed or stopped refinement rounds (Stage 7).
        refinement_queries_used: Previously searched refinement query strings for deduplication (Stage 7).
        refinement_plan: Accepted refinement queries passed from planner to search (Stage 7).
        last_new_evidence_ids: New or newly tagged E-IDs per refinement query from latest search (Stage 7).
        last_changed_count: Count of items added or retagged in the latest refinement round (Stage 7).
        trigger_fingerprints: Trigger fingerprints stored once per sufficiency gate evaluation (Stage 7).
        loop_started_at: Monotonic timestamp set at the first sufficiency gate evaluation (Stage 7).
        round_timings: Per-node duration seconds accumulated during the active refinement round (Stage 7).
        first_pass_timings: Duration seconds for first-pass search and verification nodes.
        verification_warnings: Diagnostic warnings for Stage 8 and CLI display.
        last_refinement_kept_items: Scored results retained in the latest refinement batch.
        last_refinement_dropped_items: Scored results dropped in the latest refinement batch.
        last_claims_before: Claim snapshot captured before the latest refinement round.
        stop_reason: Explicit exit reason when stopping, or None to continue refinement (Stage 7).
        unresolved_issues: Open verification issues handed off to Stage 8 Synthesis (Stage 7).
        answer: The direct path's raw answer text (Stage 5); None on the deep and shallow paths.
        direct_confidence: The direct path's own confidence, word for word; None if that path was not tried.
            Together with difficulty "shallow" it means that the direct answer was given up for a search.
        final_answer: The answer with citations, confidence and caveats (Stage 8, every path).
    """

    raw_query: str
    language: str
    intent: str
    entities: list[str]
    constraints: list[str]
    difficulty: Optional[Difficulty]
    plan: Optional[str]
    sub_queries: list[str]
    evidence: list[EvidenceItem]
    ranked_evidence: list[RankedEvidenceItem]
    evidence_store: list[StoreEvidenceItem]
    verification_report: Optional[VerificationReport]
    reports_by_round: dict[int, VerificationReport]
    report_source_rounds: dict[str, int]
    discarded_verification_report: Optional[VerificationReport]
    carried_conflicts: list[UnresolvedIssue]
    verification_report_caveat: Optional[str]
    llm_ratings_by_round: dict[int, Optional[str]]
    llm_reliability_rating: Optional[str]
    logged_multi_domain_single_source_claims: list[str]
    iteration_count: int
    refinement_history: list[RefinementRecord]
    refinement_queries_used: list[str]
    refinement_plan: list[RefinementQuery]
    last_new_evidence_ids: dict[str, list[str]]
    last_changed_count: Optional[int]
    trigger_fingerprints: list[str]
    loop_started_at: Optional[float]
    round_timings: dict[str, float]
    first_pass_timings: dict[str, float]
    verification_warnings: list[str]
    last_refinement_kept_items: list[dict[str, object]]
    last_refinement_dropped_items: list[dict[str, object]]
    last_claims_before: list[dict[str, object]]
    stop_reason: Optional[str]
    unresolved_issues: list[UnresolvedIssue]
    answer: Optional[str]
    direct_confidence: Optional[str]
    final_answer: Optional[FinalAnswer]


def create_initial_state(raw_query: str) -> ResearchState:
    """Create a default initialized ResearchState given a raw query string."""
    return {
        "raw_query": raw_query,
        "language": "en",
        "intent": "",
        "entities": [],
        "constraints": [],
        "difficulty": None,
        "plan": None,
        "sub_queries": [],
        "evidence": [],
        "ranked_evidence": [],
        "evidence_store": [],
        "verification_report": None,
        "reports_by_round": {},
        "report_source_rounds": {},
        "discarded_verification_report": None,
        "carried_conflicts": [],
        "verification_report_caveat": None,
        "llm_ratings_by_round": {},
        "llm_reliability_rating": None,
        "logged_multi_domain_single_source_claims": [],
        "iteration_count": 0,
        "refinement_history": [],
        "refinement_queries_used": [],
        "refinement_plan": [],
        "last_new_evidence_ids": {},
        "last_changed_count": None,
        "trigger_fingerprints": [],
        "loop_started_at": None,
        "round_timings": {},
        "first_pass_timings": {},
        "verification_warnings": [],
        "last_refinement_kept_items": [],
        "last_refinement_dropped_items": [],
        "last_claims_before": [],
        "stop_reason": None,
        "unresolved_issues": [],
        "answer": None,
        "direct_confidence": None,
        "final_answer": None,
    }
