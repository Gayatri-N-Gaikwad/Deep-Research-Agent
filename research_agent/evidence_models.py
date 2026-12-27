"""Pydantic schemas for the shared in-memory Evidence Store (Stage 6a).

Kept separate from research_agent/nodes/ so state.py can import these models
without creating circular imports with node modules.
"""

from typing import Any, Literal, Optional, get_args

from pydantic import BaseModel, Field, field_validator
from pydantic.json_schema import SkipJsonSchema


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
    published_date: str = ""  # as given by the search result; never guessed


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
    published_date: str = ""  # as given by the search result; never guessed


DataBasis = Literal["actual", "forecast", "unknown"]
AnswerType = Literal["explanation", "figure", "unknown"]


class Quote(BaseModel):
    """One passage copied from a cited evidence item."""

    evidence_id: str
    text: str


class Claim(BaseModel):
    """Single cross-verified claim extracted from selected evidence items."""

    claim: str
    sub_query: str
    supporting_ids: list[str] = Field(default_factory=list)
    contradicting_ids: list[str] = Field(default_factory=list)
    status: Literal["consistent", "contradicted", "single_source"]
    note: str
    primary_item_id: Optional[str] = None
    # Set only by code and hidden from the LLM schema: whether every organization the claim
    # names is backed by its own domain ("primary"), or not ("secondary").
    source_kind: SkipJsonSchema[Literal["primary", "secondary", "none"]] = "none"

    # From the LLM. The defaults are factories because a "default" key in the JSON schema can be
    # rejected by strict structured output. Code corrects data_basis where the source is clear.
    data_basis: DataBasis = Field(default_factory=lambda: "unknown")
    answer_type: AnswerType = Field(default_factory=lambda: "unknown")
    # From the LLM, for claims that give a reason; code keeps only quotes it finds on the page.
    quotes: list[Quote] = Field(default_factory=list)
    # Set only by code: how each organization is represented, by its own site ("primary"), by a
    # source that names it ("secondhand"), or by no cited source at all ("misattributed").
    organization_support: SkipJsonSchema[
        dict[str, Literal["primary", "secondhand", "misattributed"]]
    ] = Field(default_factory=dict)

    # Set only by code: the question's single year, when the claim itself states none.
    question_year: SkipJsonSchema[Optional[int]] = None

    @field_validator("data_basis", "answer_type", mode="before")
    @classmethod
    def _unknown_when_unusable(cls, value: Any, info) -> Any:
        """Read a missing or invented label as "unknown" instead of rejecting the whole report."""
        allowed = get_args(DataBasis if info.field_name == "data_basis" else AnswerType)
        return value if value in allowed else "unknown"

    @field_validator("quotes", mode="before")
    @classmethod
    def _without_malformed_quotes(cls, value: Any) -> Any:
        """Skip unusable entries: an unquoted reason is dropped later, the other claims stay."""
        return [
            quote for quote in value or []
            if isinstance(quote, Quote)
            or (isinstance(quote, dict) and all(isinstance(quote.get(key), str) for key in ("evidence_id", "text")))
        ]

    @property
    def is_primary_single_source(self) -> bool:
        """Only a verified primary source exempts a single_source claim from corroboration."""
        return self.status == "single_source" and self.source_kind == "primary"


class VerificationReport(BaseModel):
    """Cross-verification summary across deep-path evidence items."""

    claims: list[Claim] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    uncovered_sub_queries: list[str] = Field(default_factory=list)
    overall_reliability: Literal["high", "medium", "low", "unverified"]
    summary: str
    # Set only by code and hidden from the LLM schema; kept here so they follow the report.
    warnings: SkipJsonSchema[list[str]] = Field(default_factory=list)
