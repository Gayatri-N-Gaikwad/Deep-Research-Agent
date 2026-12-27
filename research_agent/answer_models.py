"""Pydantic schemas for the Stage 8 statement plan and final answer.

Labels, reasons and caveats are codes, not sentences: their wording belongs to the answer
templates, so that another language needs no change here.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

from research_agent.refinement_models import UnresolvedIssue
from research_agent.source_tiers import SourceTier

StatementLabel = Literal["fact", "attributed", "hedged", "comparison", "conflict", "withheld", "not_found"]
Confidence = Literal["high", "medium", "low"]
ReasonCode = Literal[
    # why a claim is withheld
    "figure_not_in_source", "misattributed", "not_on_page", "comparison_unchecked",
    # why it is a conflict
    "contradicted", "sides_unknown", "different_metrics",
    # why it is hedged, or attributed although several sites report it
    "weak_sources", "secondhand", "year_not_in_source", "wrong_period", "period_unknown", "possible_conflict",
    "disputed_sub_query", "disputed_figure", "same_origin", "independence_unknown",
    # what else to know about a forecast: the same publisher has another, undated, older or newer one
    "publisher_differs", "publisher_older_differs", "publisher_newer_differs",
    # which gap it is
    "uncovered", "missing_organization", "missing_figure", "unanswered_part",
    "missing_total", "missing_global_total", "missing_growth", "missing_share",
    "forecast_only", "all_withheld", "nothing_researched", "not_answered",
    # why two figures could not be compared
    "compare_missing", "compare_unmatched", "compare_unit", "compare_metric", "compare_unclear", "compare_year",
    "compare_conflict",
]
CaveatCode = Literal["publication_date_unknown", "stopped_early", "llm_not_used", "llm_unavailable", "low_tier_only"]


class Comparison(BaseModel):
    """Two matching figures, the higher one first."""

    names: list[str]
    figures: list[str]
    is_equal: bool
    year: int
    battery_only: bool


class Statement(BaseModel):
    """One claim or gap, and how the answer may present it."""

    id: str
    label: StatementLabel
    text: str
    sub_query: str
    reasons: list[ReasonCode] = Field(default_factory=list)
    is_forecast: bool = False
    sources: list[str] = Field(default_factory=list)  # names to attribute the claim to
    opposing_sources: list[str] = Field(default_factory=list)  # the other side of a conflict
    uncredited: list[str] = Field(default_factory=list)  # organizations no cited source credits
    evidence_ids: list[str] = Field(default_factory=list)
    contradicting_ids: list[str] = Field(default_factory=list)
    passages: dict[str, str] = Field(default_factory=dict)  # evidence ID -> its most relevant text
    metric_note: Optional[Literal["metric_unclear", "includes_plug_ins"]] = None  # which electric vehicles it counts
    comparison: Optional[Comparison] = None  # written by code, so the text stays empty
    compared: list[str] = Field(default_factory=list)  # the sides of a comparison that failed
    missing_sides: list[str] = Field(default_factory=list)  # those without a checked figure


class Caveat(BaseModel):
    """A remark about the whole answer."""

    code: CaveatCode
    detail: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class StatementPlan(BaseModel):
    """Everything the answer may say."""

    statements: list[Statement]
    questions: list[str] = Field(default_factory=list)  # the user's query, then the sub-queries
    caveats: list[Caveat] = Field(default_factory=list)


class AnswerSentence(BaseModel):
    """The wording of one statement, without citations: code adds those."""

    statement_id: str
    text: str


class AnswerDraft(BaseModel):
    """The wording of every statement except gaps and withheld claims, which code handles."""

    sentences: list[AnswerSentence]


class Citation(BaseModel):
    title: str
    url: str
    tier: SourceTier


class RejectedDraft(BaseModel):
    """A wording that failed the checks, saved for review and never shown in the answer."""

    statement_id: str = ""  # empty on the shallow route, where a rejected sentence has no statement yet
    attempt: int
    provider: str
    text: str
    problems: list[str]
    quotes: list[str] = Field(default_factory=list)  # shallow route only


class FinalAnswer(BaseModel):
    """The validated answer shown to the user."""

    text: str
    citations: dict[str, Citation] = Field(default_factory=dict)  # by evidence ID
    confidence: Confidence
    caveats: list[str] = Field(default_factory=list)
    unresolved_issues: list[UnresolvedIssue] = Field(default_factory=list)
    route: str
    language: str
    generator: Literal["groq", "gemini", "template", "direct"]
    template_statements: list[str] = Field(default_factory=list)  # IDs worded by the template
    rejected_drafts: list[RejectedDraft] = Field(default_factory=list)
    token_count: Optional[int] = None  # None when no LLM was called or it reported no usage
