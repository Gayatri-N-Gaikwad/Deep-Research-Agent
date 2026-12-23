"""Pydantic schemas for the shared in-memory Evidence Store (Stage 6a).

Kept separate from research_agent/nodes/ so state.py can import these models
without creating circular imports with node modules.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class EvidenceInput(BaseModel):
    """Path-agnostic candidate evidence item produced by input adapters before dedup/ID assignment."""

    url: str
    title: str = ""
    content: str = ""
    track_ids: list[int] = Field(default_factory=list)
    matched_sub_queries: list[str] = Field(default_factory=list)
    bm25_score: Optional[float] = None
    semantic_score: Optional[float] = None
    rrf_score: Optional[float] = None
    batch_index: int = 0
    rank: int
    retrieved_at: str


class Claim(BaseModel):
    """Single cross-verified claim extracted from selected evidence items."""

    claim: str
    sub_query: str
    supporting_ids: list[str] = Field(default_factory=list)
    contradicting_ids: list[str] = Field(default_factory=list)
    status: Literal["consistent", "contradicted", "single_source"]
    note: str
    primary_item_id: Optional[str] = None


class VerificationReport(BaseModel):
    """Cross-verification summary across deep-path evidence items."""

    claims: list[Claim] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    uncovered_sub_queries: list[str] = Field(default_factory=list)
    overall_reliability: Literal["high", "medium", "low", "unverified"]
    summary: str


class EvidenceItem(BaseModel):
    """Normalized, deduplicated evidence record stored in ResearchState['evidence_store']."""

    id: str
    url: str
    normalized_url: str
    domain: str
    title: str
    content: str
    track_ids: list[int] = Field(default_factory=list)
    matched_sub_queries: list[str] = Field(default_factory=list)
    bm25_score: Optional[float] = None
    semantic_score: Optional[float] = None
    rrf_score: Optional[float] = None
    batch_index: int = 0
    rank: int
    retrieved_at: str


class Claim(BaseModel):
    """Single cross-verified claim extracted from selected evidence items."""

    claim: str
    sub_query: str
    supporting_ids: list[str] = Field(default_factory=list)
    contradicting_ids: list[str] = Field(default_factory=list)
    status: Literal["consistent", "contradicted", "single_source"]
    note: str
    primary_item_id: Optional[str] = None


class VerificationReport(BaseModel):
    """Cross-verification summary across deep-path evidence items."""

    claims: list[Claim] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    uncovered_sub_queries: list[str] = Field(default_factory=list)
    overall_reliability: Literal["high", "medium", "low", "unverified"]
    summary: str
