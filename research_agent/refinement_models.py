"""Pydantic schemas for Stage 7 Sufficiency Gate and Refinement Loop.

Kept separate from research_agent/nodes/ so state.py and graph.py can import
these models without creating circular imports with node modules.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


IssueType = Literal[
    "uncovered",
    "contradicted",
    "single_source",
    "forecast_only",
    "missing_organization",
    "misattributed_source",
    "unanswered_part",
]


class RefinementQuery(BaseModel):
    """Single targeted follow-up search query proposed by the Refinement Planner."""

    query: str
    trigger: IssueType
    target: str
    target_sub_query: str
    strategy: Literal["reformulate", "find_primary_source", "find_corroboration"]
    rationale: str


class RefinementPlan(BaseModel):
    """Structured plan returned by the Refinement Planner LLM (max 3 enforced in code)."""

    queries: list[RefinementQuery] = Field(default_factory=list)


class RefinementRecord(BaseModel):
    """Audit record for one completed or stopped refinement round."""

    iteration: int
    queries: list[str] = Field(default_factory=list)
    triggers_addressed: list[str] = Field(default_factory=list)
    new_evidence_ids: list[str] = Field(default_factory=list)
    items_added: int
    items_retagged: int
    trigger_fingerprint: str
    status_counts_before: dict[str, int] = Field(default_factory=dict)
    status_counts_after: dict[str, int] = Field(default_factory=dict)
    timings: dict[str, float] = Field(default_factory=dict)
    kept_items: list[dict[str, object]] = Field(default_factory=list)
    dropped_items: list[dict[str, object]] = Field(default_factory=list)
    claims_before: list[dict[str, object]] = Field(default_factory=list)
    claims_after: list[dict[str, object]] = Field(default_factory=list)
    open_issues_before: int = 0
    uncovered_count_before: int = 0
    contradicted_count_before: int = 0
    uncovered_count_after: int = 0
    contradicted_count_after: int = 0
    llm_rating: Optional[str] = None
    final_rating: Optional[str] = None
    shown_to_verifier_ids: list[str] = Field(default_factory=list)
    stability_pinned_ids: list[str] = Field(default_factory=list)
    new_evidence_pinned_ids: list[str] = Field(default_factory=list)
    organization_pinned_ids: list[str] = Field(default_factory=list)
    stop_reason: Optional[str] = None


class UnresolvedIssue(BaseModel):
    """Open verification issue handed off to Stage 8 Synthesis on any stop."""

    type: IssueType
    sub_query: str
    target: str
    detail: str
    evidence_ids: list[str] = Field(default_factory=list)
