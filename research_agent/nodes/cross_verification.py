"""Stage 6b Cross-Verification node for the deep research path."""

import logging
import re
from typing import Optional, Sequence

from dotenv import load_dotenv

from research_agent.evidence_models import Claim, EvidenceItem, VerificationReport
from research_agent.nodes.evidence_store import select_for_verification
from research_agent.nodes.llm_providers import get_structured_llm_for_provider
from research_agent.organization_config import organization_mentioned_in_text_matches_domain
from research_agent.source_types import classify_source
from research_agent.state import ResearchState

load_dotenv()

logger = logging.getLogger(__name__)

PROMPT_CONTENT_MAX_CHARS = 1000
VERIFICATION_MAX_TOKENS = 6000
VERIFICATION_REASONING_EFFORT = "low"
ERROR_MESSAGE_MAX_CHARS = 300
_RELIABILITY_RANK = {
    "unverified": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
}
_LEADING_LIST_MARKER_RE = re.compile(r"^(?:\d+[.)]|[-*])\s*")

CROSS_VERIFICATION_SYSTEM_PROMPT = """You are a strict cross-verification auditor in a research pipeline.
Given the original query, a list of sub-queries, and numbered evidence items formatted as `[E#] Title | domain | content`,
evaluate claims across the supplied sources and return a structured VerificationReport.

Rules:
1. Use only the supplied evidence. Do not use outside facts or prior knowledge.
2. Cite ONLY exact evidence IDs present in the input (e.g. "E1", "E2"). Never invent IDs.
3. Each claim must be ONE atomic, checkable fact tied to one sub-query. Do not merge different sources' figures into a range or a list inside one claim.
4. Mark a claim status strictly as:
   - "consistent": supporting_ids span at least 2 different domains, with no contradicting_ids. Never smooth conflicting numbers into one "consistent" claim.
   - "single_source": supporting_ids come from only 1 domain, OR multiple IDs that are republished copies of one document (explain this in `note`), with no contradicting_ids.
   - "contradicted": applies ONLY when sources disagree about the same entity, the same time period, the same scope, and the same metric (with at least 1 supporting ID and at least 1 contradicting ID). If sources give different values for the same quantity, report a "contradicted" claim with the diverging sources and describe the disagreement in `conflicts`. Differences caused by different years, regions, definitions, or scopes are NOT contradictions—describe those differences in the claim's `note` instead.
5. Respect time scope: when a source describes a clearly different period from the claim, do not use it as support for the claim.
6. Items that are the same document republished (same speaker, title, or date, even on different domains) count as ONE source, not independent support—mark claims supported only by republished copies as "single_source" and explain this in `note`.
7. For each claim, set `sub_query` by copying the matching sub-query text verbatim as supplied—without numbering, bullets, or quotes—and always include at least 1 supporting ID (never place the same ID in both supporting_ids and contradicting_ids).
8. For queries asking why estimates or statistics differ, the divergence between sources must appear in `conflicts`.
9. List sub-queries that have no adequate evidence in `uncovered_sub_queries` by copying the exact sub-query text verbatim as supplied—without numbering, bullets, or quotes. Evidence that covers only one side of a comparison does not adequately cover a comparative sub-query.
10. Do not force a conclusion when the evidence is thin.
11. Set `overall_reliability` to "high", "medium", "low", or "unverified" based on corroboration, conflicts, and sub-query coverage.
12. When a claim states what a named organization reports or estimates, and one supporting item is that organization's own publication, set `primary_item_id` to that supporting item's ID. Do not change the claim's status or the report's reliability just because a primary publication is cited. Otherwise set it to null.
13. Output size limits (stay concise so the JSON fits cleanly):
   - Return at most 8 claims total, with at least 1 claim per sub-query that has evidence.
   - Keep each `claim` to at most 30 words.
   - Keep each `note` to at most 20 words (a short note is required ONLY for `single_source` claims spanning 2 or more domains; leave `note` empty or minimal otherwise).
   - Keep each `conflicts` entry to at most 25 words.
   - Keep `summary` to at most 2 sentences.
"""


class CrossVerificationError(RuntimeError):
    """Raised when cross-verification fails after retrying."""
    pass


class _SubQueryValidationError(ValueError):
    """Raised internally when a claim's sub_query does not match any supplied sub-query."""
    pass


def get_structured_llm(llm=None):
    """Instantiate structured output LLM for cross-verification.

    Uses Groq (openai/gpt-oss-120b) by default with raised completion token budget
    and low reasoning effort, or wraps the provided llm if injected.
    """
    if llm is not None:
        return llm.with_structured_output(VerificationReport)

    return get_structured_llm_for_provider(
        "groq",
        VerificationReport,
        max_tokens=VERIFICATION_MAX_TOKENS,
        reasoning_effort=VERIFICATION_REASONING_EFFORT,
    )


def _is_truncation_error(exc: Exception) -> bool:
    """Return True when an exception indicates a 400 completion-token truncation failure."""
    msg = str(exc).lower()
    has_400 = (getattr(exc, "status_code", None) == 400) or ("400" in msg)
    has_truncation_signal = any(
        term in msg for term in ("json_validate_failed", "max completion tokens", "truncated")
    )
    return has_400 and has_truncation_signal


def _truncate_error_text(exc: Optional[Exception], max_chars: int = ERROR_MESSAGE_MAX_CHARS) -> str:
    """Truncate provider error text to keep CLI exception output readable."""
    text = str(exc or "")
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _format_evidence_line(item: EvidenceItem) -> str:
    """Format an EvidenceItem for the LLM prompt, truncating content in the prompt only."""
    content = item.content
    if len(content) > PROMPT_CONTENT_MAX_CHARS:
        content = content[:PROMPT_CONTENT_MAX_CHARS].rstrip() + "..."
    return f"[{item.id}] {item.title} | {item.domain} | {content}"


def _build_user_prompt(
    raw_query: str,
    sub_queries: Sequence[str],
    selected_items: Sequence[EvidenceItem],
) -> str:
    """Build the user message containing original query, sub-queries, and selected evidence."""
    sub_queries_block = "\n".join(f'"{sq}"' for sq in sub_queries)
    evidence_block = "\n".join(_format_evidence_line(item) for item in selected_items)
    return (
        f"Original Query: {raw_query}\n\n"
        f"Sub-queries:\n{sub_queries_block}\n\n"
        f"Evidence Items:\n{evidence_block}\n\n"
        "Verify all claims across these evidence items and return VerificationReport."
    )


def _strip_one_outer_quote_pair(text: str) -> str:
    """Remove at most one matching pair of outer single or double quotes."""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        return text[1:-1].strip()
    return text


def _canonicalize_sub_query(value: str, supplied_sub_queries: Sequence[str]) -> str:
    """Canonicalize a returned sub-query against supplied_sub_queries without fuzzy matching."""
    candidate = value.strip()
    candidate = _strip_one_outer_quote_pair(candidate)
    stripped_marker = _LEADING_LIST_MARKER_RE.sub("", candidate, count=1).strip()
    if stripped_marker != candidate:
        candidate = _strip_one_outer_quote_pair(stripped_marker)

    matches = [sq for sq in supplied_sub_queries if sq.casefold() == candidate.casefold()]
    if len(matches) == 1:
        return matches[0]
    return value


def _canonicalize_claim_sub_queries(
    claims: Sequence[Claim],
    supplied_sub_queries: Sequence[str],
) -> list[Claim]:
    """Return new Claim instances with canonicalized sub_query values."""
    return [
        claim.model_copy(
            update={"sub_query": _canonicalize_sub_query(claim.sub_query, supplied_sub_queries)}
        )
        for claim in claims
    ]


def _deduplicate_claim_ids(claims: Sequence[Claim]) -> list[Claim]:
    """Deduplicate supporting_ids and contradicting_ids on each claim, preserving order."""
    deduped: list[Claim] = []
    for claim in claims:
        deduped.append(
            claim.model_copy(
                update={
                    "supporting_ids": list(dict.fromkeys(claim.supporting_ids)),
                    "contradicting_ids": list(dict.fromkeys(claim.contradicting_ids)),
                }
            )
        )
    return deduped


def _apply_domain_correction(
    claims: Sequence[Claim],
    items_by_id: dict[str, EvidenceItem],
) -> list[Claim]:
    """Downgrade 'consistent' claims whose supporting IDs span fewer than 2 domains."""
    corrected: list[Claim] = []
    for claim in claims:
        if claim.status != "consistent":
            corrected.append(claim)
            continue

        domains = {
            items_by_id[eid].domain
            for eid in claim.supporting_ids
            if eid in items_by_id
        }
        if len(domains) < 2:
            new_note = (
                f"{claim.note.rstrip()}; same-domain support"
                if claim.note.strip()
                else "same-domain support"
            )
            corrected.append(
                claim.model_copy(
                    update={
                        "status": "single_source",
                        "note": new_note,
                    }
                )
            )
        else:
            corrected.append(claim)
    return corrected


def _validate_claims(
    claims: Sequence[Claim],
    items_by_id: dict[str, EvidenceItem],
    supplied_sub_queries: set[str],
) -> list[str]:
    """Enforce hard invariants on corrected claims; raise ValueError on any violation."""
    shown_ids = set(items_by_id.keys())

    for idx, claim in enumerate(claims, start=1):
        cited = set(claim.supporting_ids) | set(claim.contradicting_ids)
        unknown_ids = sorted(cited - shown_ids)
        if unknown_ids:
            raise ValueError(
                f"Claim {idx} cited ID(s) not present in supplied evidence set: {unknown_ids}"
            )

        if not claim.supporting_ids:
            raise ValueError(f"Claim {idx} has zero supporting_ids.")

        overlap = sorted(set(claim.supporting_ids) & set(claim.contradicting_ids))
        if overlap:
            raise ValueError(
                f"Claim {idx} placed ID(s) in both supporting_ids and contradicting_ids: {overlap}"
            )

        if claim.sub_query not in supplied_sub_queries:
            raise _SubQueryValidationError(
                f"Claim {idx} sub_query {claim.sub_query!r} is not in supplied sub_queries."
            )

        supporting_domains = {items_by_id[eid].domain for eid in claim.supporting_ids}
        num_contradicting = len(claim.contradicting_ids)

        if claim.status == "consistent":
            if len(supporting_domains) < 2 or num_contradicting != 0:
                raise ValueError(
                    f"Claim {idx} marked 'consistent' requires >=2 distinct supporting domains "
                    f"and 0 contradicting_ids (got {len(supporting_domains)} domains, "
                    f"{num_contradicting} contradicting)."
                )
        elif claim.status == "contradicted":
            if num_contradicting < 1:
                raise ValueError(
                    f"Claim {idx} marked 'contradicted' requires >=1 contradicting_ids."
                )
        elif claim.status == "single_source":
            if len(supporting_domains) < 1 or num_contradicting != 0:
                raise ValueError(
                    f"Claim {idx} marked 'single_source' requires >=1 supporting domain "
                    f"and 0 contradicting_ids (got {len(supporting_domains)} domains, "
                    f"{num_contradicting} contradicting)."
                )
            if len(supporting_domains) >= 2 and not claim.note.strip():
                raise ValueError(
                    f"Claim {idx} marked 'single_source' spans {len(supporting_domains)} "
                    "supporting domains and must explain why in a non-empty note."
                )

    multi_domain_keys: list[str] = []
    for claim in claims:
        if claim.status == "single_source":
            supporting_domains = {items_by_id[eid].domain for eid in claim.supporting_ids}
            if len(supporting_domains) >= 2:
                normalized_query = " ".join(claim.sub_query.split()).casefold()
                normalized_claim = " ".join(claim.claim.split()).casefold()
                multi_domain_keys.append(f"{normalized_query}|{normalized_claim}")
    return multi_domain_keys


def _validate_primary_item_ids(
    claims: Sequence[Claim],
    items_by_id: dict[str, EvidenceItem],
) -> list[Claim]:
    """Keep primary attribution only when deterministic evidence checks pass."""
    validated: list[Claim] = []
    for claim in claims:
        primary_id = claim.primary_item_id
        item = items_by_id.get(primary_id) if primary_id else None
        valid = bool(
            item is not None
            and primary_id in claim.supporting_ids
            and classify_source(item.domain) != "user_generated"
            and organization_mentioned_in_text_matches_domain(claim.claim, item.domain)
        )
        validated.append(
            claim if valid else claim.model_copy(update={"primary_item_id": None})
        )
    return validated


def _is_valid_primary_single_source(claim: Claim) -> bool:
    """Recognize only sanitized primary attribution for single_source claims."""
    return (
        claim.status == "single_source"
        and claim.primary_item_id is not None
        and claim.primary_item_id in claim.supporting_ids
    )


def _merge_uncovered_sub_queries(
    code_uncovered: Sequence[str],
    llm_uncovered: Sequence[str],
    supplied_sub_queries: Sequence[str],
) -> list[str]:
    """Merge code-computed and LLM-reported uncovered sub-queries (supplied ones only)."""
    supplied_set = set(supplied_sub_queries)
    canonical_llm = [_canonicalize_sub_query(sq, supplied_sub_queries) for sq in llm_uncovered]
    filtered_llm = [sq for sq in canonical_llm if sq in supplied_set]
    return list(dict.fromkeys([*code_uncovered, *filtered_llm]))


def _apply_reliability_cap(
    llm_rating: str,
    claims: Sequence[Claim],
    uncovered_sub_queries: Sequence[str],
) -> str:
    """Apply deterministic reliability cap; LLM may keep or downgrade, never upgrade."""
    # "unverified" is produced only by the short-circuit path; normalize if returned by the LLM.
    effective_llm = "low" if llm_rating == "unverified" else llm_rating

    if any(claim.status == "contradicted" for claim in claims):
        cap, reason = "low", "contradicted claim"
    elif uncovered_sub_queries:
        cap, reason = "low", "uncovered sub-queries"
    elif not claims:
        cap, reason = "low", "no valid claims"
    else:
        rating_claims = [claim for claim in claims if not _is_valid_primary_single_source(claim)]
        single_source_count = sum(1 for claim in rating_claims if claim.status == "single_source")
        if rating_claims and single_source_count > (len(rating_claims) / 2):
            cap, reason = "medium", ">50% single_source"
        else:
            cap, reason = "high", ""

    final_rating = (
        effective_llm
        if _RELIABILITY_RANK[effective_llm] <= _RELIABILITY_RANK[cap]
        else cap
    )
    if _RELIABILITY_RANK[cap] < _RELIABILITY_RANK[effective_llm]:
        logger.info(
            "reliability capped: llm=%s, final=%s (%s)",
            effective_llm,
            final_rating,
            reason,
        )
    return final_rating


def cross_verification(
    state: ResearchState,
    llm=None,
    selected_items: Optional[Sequence[EvidenceItem]] = None,
) -> ResearchState:
    """Verify deep-path evidence claims across independent sources and flag conflicts.

    Selects evidence per sub-query via ``select_for_verification`` when
    ``selected_items`` is omitted. When ``selected_items`` is supplied, skips
    internal selection, computes code-uncovered sub-queries from the whole
    ``evidence_store``, and validates cited IDs against ``selected_items``.
    Invokes Groq with 1 retry on error/validation failure and applies
    deterministic domain correction, hard validation, coverage union, and
    reliability capping.
    """
    raw_query = state.get("raw_query", "") or ""
    sub_queries = state.get("sub_queries", []) or []
    evidence_store = state.get("evidence_store", []) or []

    if not sub_queries:
        logger.warning("Cross-verification skipped: no sub-queries were available in state.")
        return {
            **state,
            "llm_reliability_rating": None,
            "verification_report": VerificationReport(
                claims=[],
                conflicts=[],
                uncovered_sub_queries=[],
                overall_reliability="unverified",
                summary="Verification skipped because no sub-queries were available.",
            ),
        }

    if selected_items is None:
        selected_list, code_uncovered = select_for_verification(evidence_store, sub_queries)
    else:
        selected_list = list(selected_items)
        code_uncovered = [
            sq
            for sq in sub_queries
            if not any(sq in item.matched_sub_queries for item in evidence_store)
        ]

    if not evidence_store or not selected_list:
        return {
            **state,
            "llm_reliability_rating": None,
            "verification_report": VerificationReport(
                claims=[],
                conflicts=[],
                uncovered_sub_queries=list(dict.fromkeys(sub_queries)),
                overall_reliability="unverified",
                summary="No matching evidence was available in the store for verification.",
            ),
        }

    items_by_id = {item.id: item for item in selected_list}
    supplied_sub_queries = set(sub_queries)
    structured_llm = get_structured_llm(llm=llm)

    base_messages = [
        {"role": "system", "content": CROSS_VERIFICATION_SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(raw_query, sub_queries, selected_list)},
    ]

    last_error: Optional[Exception] = None
    retry_instruction: Optional[str] = None
    max_attempts = 2

    for attempt in range(max_attempts):
        attempt_messages = list(base_messages)
        if attempt > 0 and retry_instruction:
            attempt_messages.append(
                {
                    "role": "user",
                    "content": retry_instruction,
                }
            )

        try:
            raw_result = structured_llm.invoke(attempt_messages)
            if isinstance(raw_result, dict):
                report = VerificationReport(**raw_result)
            elif isinstance(raw_result, VerificationReport):
                report = raw_result
            else:
                raise ValueError(
                    f"Unexpected response format from structured LLM: {type(raw_result)}"
                )

            deduped_claims = _deduplicate_claim_ids(report.claims)
            canonical_claims = _canonicalize_claim_sub_queries(deduped_claims, sub_queries)
            corrected_claims = _apply_domain_correction(canonical_claims, items_by_id)
            multi_domain_keys = _validate_claims(
                corrected_claims, items_by_id, supplied_sub_queries
            )
            corrected_claims = _validate_primary_item_ids(corrected_claims, items_by_id)

            logged_claims = list(state.get("logged_multi_domain_single_source_claims", []) or [])
            for claim, key in zip(
                [
                    claim for claim in corrected_claims
                    if claim.status == "single_source"
                    and len({items_by_id[eid].domain for eid in claim.supporting_ids}) >= 2
                ],
                multi_domain_keys,
            ):
                if key not in logged_claims:
                    logger.info("single_source with multiple domains: %s", claim.note)
                    logged_claims.append(key)

            final_uncovered = _merge_uncovered_sub_queries(
                code_uncovered,
                report.uncovered_sub_queries,
                sub_queries,
            )
            llm_rating = report.overall_reliability
            final_reliability = _apply_reliability_cap(
                llm_rating,
                corrected_claims,
                final_uncovered,
            )

            final_report = report.model_copy(
                update={
                    "claims": corrected_claims,
                    "uncovered_sub_queries": final_uncovered,
                    "overall_reliability": final_reliability,
                }
            )
            return {
                **state,
                "verification_report": final_report,
                "llm_reliability_rating": llm_rating,
                "logged_multi_domain_single_source_claims": logged_claims,
            }
        except _SubQueryValidationError as exc:
            last_error = exc
            exact_list = "\n".join(f'"{sq}"' for sq in sub_queries)
            retry_instruction = (
                f"Your previous VerificationReport failed validation: {exc} "
                "Each claim's sub_query must match one of the exact supplied sub-queries below. "
                f"Copy one of them verbatim (without numbering, bullets, or quotes):\n{exact_list}"
            )
        except ValueError as exc:
            last_error = exc
            retry_instruction = (
                f"Your previous VerificationReport failed validation: {exc} "
                "Fix all issues and return a valid VerificationReport."
            )
        except Exception as exc:
            last_error = exc
            if _is_truncation_error(exc):
                retry_instruction = (
                    "Your previous output was truncated before completing a valid document. "
                    "Return at most 5 claims total with shorter claim, note, conflict, and summary text."
                )
            else:
                retry_instruction = None

    raise CrossVerificationError(
        f"Cross-verification failed after 1 retry for query '{raw_query}'. "
        f"Error: {_truncate_error_text(last_error)}"
    ) from last_error
