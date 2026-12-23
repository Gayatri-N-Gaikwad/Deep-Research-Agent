"""Mocked unit tests for Stage 6b cross_verification node (zero API calls)."""

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from research_agent.evidence_models import Claim, EvidenceItem, VerificationReport
from research_agent.nodes.cross_verification import (
    CROSS_VERIFICATION_SYSTEM_PROMPT,
    ERROR_MESSAGE_MAX_CHARS,
    PROMPT_CONTENT_MAX_CHARS,
    VERIFICATION_MAX_TOKENS,
    VERIFICATION_REASONING_EFFORT,
    CrossVerificationError,
    _build_user_prompt,
    _apply_reliability_cap,
    _validate_primary_item_ids,
    cross_verification,
    get_structured_llm,
)
from research_agent.state import create_initial_state

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "probe_outputs"


def _load_fixture(filename: str) -> dict:
    return json.loads((FIXTURES_DIR / filename).read_text(encoding="utf-8"))


def _make_item(
    evidence_id: str,
    domain: str,
    sub_queries: list[str],
    rank: int,
    title: str = "Title",
    content: str = "Content",
) -> EvidenceItem:
    return EvidenceItem(
        id=evidence_id,
        url=f"https://{domain}/{evidence_id.lower()}",
        normalized_url=f"https://{domain}/{evidence_id.lower()}",
        domain=domain,
        title=title,
        content=content,
        track_ids=[0],
        matched_sub_queries=sub_queries,
        batch_index=0,
        rank=rank,
        retrieved_at="2026-01-01T00:00:00Z",
    )


def _store_from_fixture(fixture: dict, sq_assignments: dict[str, list[str]]) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    for idx, raw in enumerate(fixture["evidence"], start=1):
        items.append(
            EvidenceItem(
                id=raw["id"],
                url=f"https://{raw['domain']}/{raw['id'].lower()}",
                normalized_url=f"https://{raw['domain']}/{raw['id'].lower()}",
                domain=raw["domain"],
                title=raw["title"],
                content=raw["content"],
                track_ids=[0],
                matched_sub_queries=sq_assignments.get(raw["id"], []),
                batch_index=0,
                rank=idx,
                retrieved_at="2026-01-01T00:00:00Z",
            )
        )
    return items


class _SequenceStructuredLLM:
    """Mock LLM whose .with_structured_output() yields responses from a sequence."""

    def __init__(self, responses: list[object]):
        self._responses = list(responses)
        self.calls: list[object] = []

    def with_structured_output(self, _schema):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        if not self._responses:
            raise AssertionError("Unexpected extra LLM invocation")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def test_fixture1_two_domains_agree_consistent():
    """1. Two sources on different domains agree -> consistent (fixture 1)."""
    fixture = _load_fixture("set1_clean_agreement.json")
    sub_queries = fixture["sub_queries"]
    store = _store_from_fixture(
        fixture,
        {
            "E1": [sub_queries[0]],
            "E2": [sub_queries[0]],
            "E3": [sub_queries[1]],
            "E4": [sub_queries[1]],
            "E5": [sub_queries[2]],
            "E6": [sub_queries[2]],
        },
    )
    mock_llm = _SequenceStructuredLLM([fixture["response"]])
    state = {
        **create_initial_state("India economic indicators"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    out = cross_verification(state, llm=mock_llm)
    report = out["verification_report"]
    assert isinstance(report, VerificationReport)
    assert len(report.claims) == 3
    assert all(c.status == "consistent" for c in report.claims)
    assert report.claims[1].primary_item_id == "E3"
    assert report.overall_reliability == "high"
    assert report.uncovered_sub_queries == []
    assert len(mock_llm.calls) == 1
    assert out["llm_reliability_rating"] == "high"


def test_primary_item_id_is_kept_for_named_organization_publication():
    claim = Claim(
        claim="IEA estimates that capacity will grow.", sub_query="sq",
        supporting_ids=["E1"], status="single_source", note="One publisher",
        primary_item_id="E1",
    )
    checked = _validate_primary_item_ids([claim], {"E1": _make_item("E1", "iea.org", ["sq"], 1)})
    assert checked[0].primary_item_id == "E1"
    assert checked[0].status == "single_source"


@pytest.mark.parametrize(
    "claim_text,domain,primary_id,supporting,expected",
    [
        ("IEA estimates growth.", "unrelated.org", "E1", ["E1"], None),
        ("IEA estimates growth.", "medium.com", "E1", ["E1"], None),
        ("IEA estimates growth.", "iea.org", "E2", ["E1"], None),
        ("IEA estimates growth.", "iea.org", "E1", [], None),
    ],
)
def test_invalid_primary_item_id_is_removed(claim_text, domain, primary_id, supporting, expected):
    claim = Claim(
        claim=claim_text, sub_query="sq", supporting_ids=supporting,
        status="single_source", note="One source", primary_item_id=primary_id,
    )
    item = _make_item("E1", domain, ["sq"], 1)
    checked = _validate_primary_item_ids([claim], {"E1": item})
    assert checked[0].primary_item_id == expected


def test_valid_primary_single_source_is_excluded_from_reliability_share():
    claims = [
        Claim(
            claim="IEA reports a value.", sub_query="sq", supporting_ids=["E1"],
            status="single_source", note="", primary_item_id="E1",
        ),
        Claim(
            claim="IEA reports another value.", sub_query="sq", supporting_ids=["E1"],
            status="single_source", note="", primary_item_id="E1",
        ),
        Claim(
            claim="Another report.", sub_query="sq", supporting_ids=["E2"],
            status="single_source", note="",
        ),
        Claim(
            claim="Corroborated one.", sub_query="sq", supporting_ids=["E1", "E2"],
            status="consistent", note="",
        ),
        Claim(
            claim="Corroborated two.", sub_query="sq", supporting_ids=["E1", "E2"],
            status="consistent", note="",
        ),
    ]
    assert _apply_reliability_cap("high", claims, []) == "high"


def test_primary_attribution_does_not_exempt_contradicted_claim():
    contradicted = Claim(
        claim="IEA reports a disputed value.", sub_query="sq",
        supporting_ids=["E1"], contradicting_ids=["E2"],
        status="contradicted", note="Conflict", primary_item_id="E1",
    )
    assert _apply_reliability_cap("high", [contradicted], []) == "low"


def test_multi_domain_single_source_logs_once_across_verification_passes(caplog):
    sub_queries = ["What did the report state?"]
    store = [
        _make_item("E1", "publisher-one.org", sub_queries, 1),
        _make_item("E2", "publisher-two.org", sub_queries, 2),
    ]
    report = VerificationReport(
        claims=[Claim(
            claim="A report stated a value.", sub_query=sub_queries[0],
            supporting_ids=["E1", "E2"], status="single_source",
            note="The items republish the same report.",
        )],
        conflicts=[], uncovered_sub_queries=[], overall_reliability="medium", summary="One source.",
    )
    llm = _SequenceStructuredLLM([report, report])
    state = {
        **create_initial_state("report value"), "sub_queries": sub_queries,
        "evidence_store": store,
    }
    with caplog.at_level(logging.INFO):
        first = cross_verification(state, llm=llm)
        cross_verification(first, llm=llm)
    messages = [record.message for record in caplog.records if "single_source with multiple domains" in record.message]
    assert len(messages) == 1


def test_same_domain_supporters_downgraded_and_pass_validation():
    """2. Two supporters on the same domain -> downgraded to single_source with note and passes."""
    sub_queries = ["What is the policy rate?"]
    store = [
        _make_item("E1", "reuters.com", sub_queries, rank=1),
        _make_item("E2", "reuters.com", sub_queries, rank=2),
    ]
    raw_report = VerificationReport(
        claims=[
            Claim(
                claim="Policy rate is 6.25%.",
                sub_query=sub_queries[0],
                supporting_ids=["E1", "E2"],
                contradicting_ids=[],
                status="consistent",
                note="Two articles agree",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="Consistent.",
    )
    mock_llm = _SequenceStructuredLLM([raw_report])
    state = {
        **create_initial_state("Policy rate"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    out = cross_verification(state, llm=mock_llm)
    report = out["verification_report"]
    assert report is not None
    assert report.claims[0].status == "single_source"
    assert "same-domain support" in report.claims[0].note
    assert report.overall_reliability == "medium"
    assert len(mock_llm.calls) == 1


def test_fixture2_supporting_and_contradicting_contradicted():
    """3. Supporting and contradicting sources -> contradicted (fixture 2)."""
    fixture = _load_fixture("set2_contradiction.json")
    sub_queries = fixture["sub_queries"]
    store = _store_from_fixture(
        fixture,
        {
            "E1": [sub_queries[0]],
            "E2": [sub_queries[0]],
            "E3": [sub_queries[1]],
            "E4": [sub_queries[1]],
            "E5": [sub_queries[2]],
            "E6": [sub_queries[2]],
        },
    )
    mock_llm = _SequenceStructuredLLM([fixture["response"]])
    state = {
        **create_initial_state("EV market 2024"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    out = cross_verification(state, llm=mock_llm)
    report = out["verification_report"]
    assert report is not None
    assert report.claims[0].status == "contradicted"
    assert report.claims[0].supporting_ids == ["E1"]
    assert report.claims[0].contradicting_ids == ["E2"]
    assert len(report.conflicts) == 1


def test_one_supporter_single_source():
    """4. One supporter -> single_source."""
    sub_queries = ["What is the threshold?"]
    store = [_make_item("E1", "example.org", sub_queries, rank=1)]
    raw_report = VerificationReport(
        claims=[
            Claim(
                claim="Threshold is 10%.",
                sub_query=sub_queries[0],
                supporting_ids=["E1"],
                contradicting_ids=[],
                status="single_source",
                note="Single source.",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="One source.",
    )
    mock_llm = _SequenceStructuredLLM([raw_report])
    state = {
        **create_initial_state("Threshold"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    out = cross_verification(state, llm=mock_llm)
    assert out["verification_report"].claims[0].status == "single_source"


def test_hallucinated_id_rejected_retried_once_then_raises():
    """5. Hallucinated ID -> rejected, retried once with feedback, then raises."""
    sub_queries = ["Q1"]
    store = [_make_item("E1", "a.com", sub_queries, rank=1)]
    bad_report = VerificationReport(
        claims=[
            Claim(
                claim="Fact",
                sub_query="Q1",
                supporting_ids=["E1", "E99"],
                contradicting_ids=[],
                status="single_source",
                note="n",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s",
    )
    mock_llm = _SequenceStructuredLLM([bad_report, bad_report])
    state = {
        **create_initial_state("Q1"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    with pytest.raises(CrossVerificationError) as exc_info:
        cross_verification(state, llm=mock_llm)

    assert len(mock_llm.calls) == 2
    assert "E99" in str(exc_info.value)
    # Second call includes correction instruction
    assert "failed validation" in mock_llm.calls[1][-1]["content"]


def test_id_in_store_but_not_shown_to_llm_rejected():
    """6. ID that exists in evidence_store but was not selected/shown to LLM -> rejected."""
    sub_queries = ["Q1"]
    # per_sub_query=3 selects E1, E2, E3; E4 stays in store but is not shown to LLM
    store = [
        _make_item("E1", "a.com", sub_queries, rank=1),
        _make_item("E2", "b.com", sub_queries, rank=2),
        _make_item("E3", "c.com", sub_queries, rank=3),
        _make_item("E4", "d.com", sub_queries, rank=4),
    ]
    bad_report = VerificationReport(
        claims=[
            Claim(
                claim="Fact",
                sub_query="Q1",
                supporting_ids=["E1", "E4"],
                contradicting_ids=[],
                status="consistent",
                note="n",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="s",
    )
    mock_llm = _SequenceStructuredLLM([bad_report, bad_report])
    state = {
        **create_initial_state("Q1"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    with pytest.raises(CrossVerificationError) as exc_info:
        cross_verification(state, llm=mock_llm)

    assert "E4" in str(exc_info.value)


def test_status_and_id_mismatch_rejected():
    """7. Status and ID mismatch -> rejected."""
    sub_queries = ["Q1"]
    store = [
        _make_item("E1", "a.com", sub_queries, rank=1),
        _make_item("E2", "b.com", sub_queries, rank=2),
    ]
    # Marked consistent with contradicting_ids
    bad_consistent = VerificationReport(
        claims=[
            Claim(
                claim="Fact",
                sub_query="Q1",
                supporting_ids=["E1", "E2"],
                contradicting_ids=["E2"],
                status="consistent",
                note="n",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="s",
    )
    # Marked contradicted with zero contradicting_ids
    bad_contradicted = VerificationReport(
        claims=[
            Claim(
                claim="Fact",
                sub_query="Q1",
                supporting_ids=["E1"],
                contradicting_ids=[],
                status="contradicted",
                note="n",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s",
    )
    # Marked single_source with contradicting_ids
    bad_single_source = VerificationReport(
        claims=[
            Claim(
                claim="Fact",
                sub_query="Q1",
                supporting_ids=["E1"],
                contradicting_ids=["E2"],
                status="single_source",
                note="n",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="s",
    )

    state = {
        **create_initial_state("Q1"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    with pytest.raises(CrossVerificationError):
        cross_verification(state, llm=_SequenceStructuredLLM([bad_consistent, bad_consistent]))

    with pytest.raises(CrossVerificationError):
        cross_verification(state, llm=_SequenceStructuredLLM([bad_contradicted, bad_contradicted]))

    with pytest.raises(CrossVerificationError):
        cross_verification(state, llm=_SequenceStructuredLLM([bad_single_source, bad_single_source]))


def test_single_source_multiple_domains_with_note_passes_and_logs(caplog):
    """single_source with >=2 supporting domains and a non-empty note passes and logs."""
    sub_queries = ["Q1"]
    store = [
        _make_item("E1", "unpress.org", sub_queries, rank=1),
        _make_item("E2", "dailywireworld.net", sub_queries, rank=2),
    ]
    report = VerificationReport(
        claims=[
            Claim(
                claim="Speech announced target.",
                sub_query="Q1",
                supporting_ids=["E1", "E2"],
                contradicting_ids=[],
                status="single_source",
                note="Both E1 and E2 republish the same speech.",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="Republished speech.",
    )
    state = {
        **create_initial_state("Q1"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    with caplog.at_level(logging.INFO, logger="research_agent.nodes.cross_verification"):
        out = cross_verification(state, llm=_SequenceStructuredLLM([report]))

    assert out["verification_report"].claims[0].status == "single_source"
    assert "single_source with multiple domains: Both E1 and E2 republish the same speech." in caplog.text


def test_single_source_multiple_domains_empty_note_rejected():
    """single_source with >=2 supporting domains and empty note fails validation, retries, and raises."""
    sub_queries = ["Q1"]
    store = [
        _make_item("E1", "unpress.org", sub_queries, rank=1),
        _make_item("E2", "dailywireworld.net", sub_queries, rank=2),
    ]
    bad_report = VerificationReport(
        claims=[
            Claim(
                claim="Speech announced target.",
                sub_query="Q1",
                supporting_ids=["E1", "E2"],
                contradicting_ids=[],
                status="single_source",
                note="   ",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="s",
    )
    mock_llm = _SequenceStructuredLLM([bad_report, bad_report])
    state = {
        **create_initial_state("Q1"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    with pytest.raises(CrossVerificationError) as exc_info:
        cross_verification(state, llm=mock_llm)
    assert len(mock_llm.calls) == 2
    assert "non-empty note" in str(exc_info.value)


def test_zero_support_claim_rejected():
    """8. Zero-support claim -> rejected."""
    sub_queries = ["Q1"]
    store = [_make_item("E1", "a.com", sub_queries, rank=1)]
    bad_report = VerificationReport(
        claims=[
            Claim(
                claim="Unsupported",
                sub_query="Q1",
                supporting_ids=[],
                contradicting_ids=["E1"],
                status="contradicted",
                note="n",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s",
    )
    state = {
        **create_initial_state("Q1"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    with pytest.raises(CrossVerificationError) as exc_info:
        cross_verification(state, llm=_SequenceStructuredLLM([bad_report, bad_report]))
    assert "zero supporting_ids" in str(exc_info.value)


def test_same_id_in_supporting_and_contradicting_rejected():
    """9. Same ID in supporting_ids and contradicting_ids -> rejected."""
    sub_queries = ["Q1"]
    store = [_make_item("E1", "a.com", sub_queries, rank=1)]
    bad_report = VerificationReport(
        claims=[
            Claim(
                claim="Self conflict",
                sub_query="Q1",
                supporting_ids=["E1"],
                contradicting_ids=["E1"],
                status="contradicted",
                note="n",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s",
    )
    state = {
        **create_initial_state("Q1"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    with pytest.raises(CrossVerificationError) as exc_info:
        cross_verification(state, llm=_SequenceStructuredLLM([bad_report, bad_report]))
    assert "both supporting_ids and contradicting_ids" in str(exc_info.value)


def test_claim_with_unknown_sub_query_rejected():
    """10. Claim whose sub_query is not in the supplied list -> rejected."""
    sub_queries = ["Q1"]
    store = [_make_item("E1", "a.com", sub_queries, rank=1)]
    bad_report = VerificationReport(
        claims=[
            Claim(
                claim="Fact",
                sub_query="Invented sub-query",
                supporting_ids=["E1"],
                contradicting_ids=[],
                status="single_source",
                note="n",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s",
    )
    state = {
        **create_initial_state("Q1"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    with pytest.raises(CrossVerificationError) as exc_info:
        cross_verification(state, llm=_SequenceStructuredLLM([bad_report, bad_report]))
    assert "Invented sub-query" in str(exc_info.value)


def test_malformed_output_retries_once_and_raises_error():
    """11. Malformed output follows existing node retry behavior and raises CrossVerificationError."""
    sub_queries = ["Q1"]
    store = [_make_item("E1", "a.com", sub_queries, rank=1)]
    mock_llm = _SequenceStructuredLLM(["not-a-report", "still-bad"])
    state = {
        **create_initial_state("Q1"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    with pytest.raises(CrossVerificationError):
        cross_verification(state, llm=mock_llm)
    assert len(mock_llm.calls) == 2


def test_empty_store_skips_llm_and_returns_unverified():
    """12. Empty evidence_store -> no LLM call, returns 'unverified'."""
    mock_llm = MagicMock()
    sub_queries = ["Q1", "Q2"]
    state = {
        **create_initial_state("Query"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": [],
    }

    out = cross_verification(state, llm=mock_llm)
    mock_llm.with_structured_output.assert_not_called()
    report = out["verification_report"]
    assert report is not None
    assert report.overall_reliability == "unverified"
    assert report.claims == []
    assert report.uncovered_sub_queries == sub_queries


def test_no_sub_query_has_matching_evidence_skips_llm_returns_unverified():
    """13. No sub-query has matching evidence -> no LLM call, returns 'unverified'."""
    mock_llm = MagicMock()
    sub_queries = ["Q1", "Q2"]
    store = [_make_item("E1", "a.com", ["Unrelated sub-query"], rank=1)]
    state = {
        **create_initial_state("Query"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    out = cross_verification(state, llm=mock_llm)
    mock_llm.with_structured_output.assert_not_called()
    report = out["verification_report"]
    assert report is not None
    assert report.overall_reliability == "unverified"
    assert report.claims == []
    assert report.uncovered_sub_queries == sub_queries


def test_uncovered_sub_query_enforced_even_if_llm_omits_it():
    """14. Uncovered sub-query appears in uncovered_sub_queries even if LLM omits it."""
    sub_queries = ["Q1", "Q_missing"]
    store = [_make_item("E1", "a.com", ["Q1"], rank=1)]
    llm_report = VerificationReport(
        claims=[
            Claim(
                claim="Q1 fact",
                sub_query="Q1",
                supporting_ids=["E1"],
                contradicting_ids=[],
                status="single_source",
                note="n",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=["Unknown non-supplied sq"],  # omitted Q_missing and added bogus sq
        overall_reliability="high",
        summary="s",
    )
    mock_llm = _SequenceStructuredLLM([llm_report])
    state = {
        **create_initial_state("Query"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    out = cross_verification(state, llm=mock_llm)
    report = out["verification_report"]
    assert report is not None
    assert report.uncovered_sub_queries == ["Q_missing"]
    assert report.overall_reliability == "low"


def test_reliability_caps_and_no_upgrade(caplog):
    """15. Reliability cap: fixture 2 medium->low, LLM low never upgraded, >50% single_source->medium, claims=[]->low."""
    # (a) Fixture 2 raw output rated 'medium' despite a contradicted claim -> final 'low'
    fixture2 = _load_fixture("set2_contradiction.json")
    sub_queries2 = fixture2["sub_queries"]
    store2 = _store_from_fixture(
        fixture2,
        {
            "E1": [sub_queries2[0]],
            "E2": [sub_queries2[0]],
            "E3": [sub_queries2[1]],
            "E4": [sub_queries2[1]],
            "E5": [sub_queries2[2]],
            "E6": [sub_queries2[2]],
        },
    )
    with caplog.at_level(logging.INFO, logger="research_agent.nodes.cross_verification"):
        out2 = cross_verification(
            {
                **create_initial_state("EV"),
                "difficulty": "deep",
                "sub_queries": sub_queries2,
                "evidence_store": store2,
            },
            llm=_SequenceStructuredLLM([fixture2["response"]]),
        )
    assert out2["verification_report"].overall_reliability == "low"
    assert "reliability capped: llm=medium, final=low (contradicted claim)" in caplog.text

    # (b) LLM rating of 'low' is never upgraded even when all claims are consistent
    sub_queries_ok = ["Q1"]
    store_ok = [
        _make_item("E1", "a.com", sub_queries_ok, rank=1),
        _make_item("E2", "b.com", sub_queries_ok, rank=2),
    ]
    low_report = VerificationReport(
        claims=[
            Claim(
                claim="Agreed fact",
                sub_query="Q1",
                supporting_ids=["E1", "E2"],
                contradicting_ids=[],
                status="consistent",
                note="n",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s",
    )
    out_low = cross_verification(
        {
            **create_initial_state("Q1"),
            "difficulty": "deep",
            "sub_queries": sub_queries_ok,
            "evidence_store": store_ok,
        },
        llm=_SequenceStructuredLLM([low_report]),
    )
    assert out_low["verification_report"].overall_reliability == "low"

    # (c) >50% single_source caps 'high' -> 'medium'
    sq_multi = ["Q1", "Q2", "Q3"]
    store_multi = [
        _make_item("E1", "a.com", ["Q1"], rank=1),
        _make_item("E2", "b.com", ["Q2"], rank=2),
        _make_item("E3", "c.com", ["Q3"], rank=3),
        _make_item("E4", "d.com", ["Q3"], rank=4),
    ]
    report_2_of_3_single = VerificationReport(
        claims=[
            Claim(claim="C1", sub_query="Q1", supporting_ids=["E1"], contradicting_ids=[], status="single_source", note="n"),
            Claim(claim="C2", sub_query="Q2", supporting_ids=["E2"], contradicting_ids=[], status="single_source", note="n"),
            Claim(claim="C3", sub_query="Q3", supporting_ids=["E3", "E4"], contradicting_ids=[], status="consistent", note="n"),
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="s",
    )
    out_med = cross_verification(
        {
            **create_initial_state("Q"),
            "difficulty": "deep",
            "sub_queries": sq_multi,
            "evidence_store": store_multi,
        },
        llm=_SequenceStructuredLLM([report_2_of_3_single]),
    )
    assert out_med["verification_report"].overall_reliability == "medium"

    # (d) claims=[] with non-empty selected_items is allowed and capped to 'low'
    empty_claims_report = VerificationReport(
        claims=[],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="No verifiable claims.",
    )
    out_empty_claims = cross_verification(
        {
            **create_initial_state("Q1"),
            "difficulty": "deep",
            "sub_queries": sub_queries_ok,
            "evidence_store": store_ok,
        },
        llm=_SequenceStructuredLLM([empty_claims_report]),
    )
    assert out_empty_claims["verification_report"].claims == []
    assert out_empty_claims["verification_report"].overall_reliability == "low"


def test_fixture3_weak_coverage_republished_speech_and_uncovered():
    """16. Weak-coverage fixture 3: republished speech stays one source, uncovered sub-query listed."""
    fixture = _load_fixture("set3_weak_coverage.json")
    sub_queries = fixture["sub_queries"]
    store = _store_from_fixture(
        fixture,
        {
            "E1": [sub_queries[0]],
            "E2": [sub_queries[0]],
            "E3": [sub_queries[1]],
            "E4": [],
        },
    )
    state = {
        **create_initial_state("Climate finance and offshore wind"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    out = cross_verification(state, llm=_SequenceStructuredLLM([fixture["response"]]))
    report = out["verification_report"]
    assert report is not None
    assert report.claims[0].status == "single_source"
    assert report.uncovered_sub_queries == [sub_queries[2]]
    assert report.overall_reliability == "low"


def test_store_content_untouched_after_prompt_truncation():
    """17. Store content is untouched after prompt truncation to ~1000 characters."""
    long_content = "Start " + ("Z" * 1800) + " TAIL_MUST_SURVIVE"
    sub_queries = ["Q1"]
    store = [_make_item("E1", "a.com", sub_queries, rank=1, content=long_content)]
    llm_report = VerificationReport(
        claims=[
            Claim(
                claim="Fact",
                sub_query="Q1",
                supporting_ids=["E1"],
                contradicting_ids=[],
                status="single_source",
                note="n",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s",
    )
    mock_llm = _SequenceStructuredLLM([llm_report])
    state = {
        **create_initial_state("Q1"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    out = cross_verification(state, llm=mock_llm)
    prompt_sent = mock_llm.calls[0][1]["content"]
    assert "TAIL_MUST_SURVIVE" not in prompt_sent
    assert len(prompt_sent) < len(long_content) + 400
    assert PROMPT_CONTENT_MAX_CHARS == 1000
    assert out["evidence_store"][0].content == long_content
    assert out["evidence_store"][0].content.endswith("TAIL_MUST_SURVIVE")


def test_duplicate_ids_on_claim_deduplicated_before_correction_and_validation():
    """Duplicate supporting_ids/contradicting_ids are deduplicated order-preservingly before Step A/B."""
    sub_queries = ["Q1"]
    store = [_make_item("E1", "a.com", sub_queries, rank=1)]
    raw_report = VerificationReport(
        claims=[
            Claim(
                claim="Fact",
                sub_query="Q1",
                supporting_ids=["E1", "E1"],
                contradicting_ids=[],
                status="consistent",
                note="Repeated ID",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="s",
    )
    state = {
        **create_initial_state("Q1"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    out = cross_verification(state, llm=_SequenceStructuredLLM([raw_report]))
    claim = out["verification_report"].claims[0]
    assert claim.supporting_ids == ["E1"]
    assert claim.status == "single_source"
    assert "same-domain support" in claim.note


def test_empty_sub_queries_short_circuits_with_warning(caplog):
    """Empty state['sub_queries'] on deep short-circuits to unverified, logs warning, no LLM call."""
    mock_llm = MagicMock()
    store = [_make_item("E1", "a.com", ["Q1"], rank=1)]
    state = {
        **create_initial_state("Query"),
        "difficulty": "deep",
        "sub_queries": [],
        "evidence_store": store,
    }

    with caplog.at_level(logging.WARNING, logger="research_agent.nodes.cross_verification"):
        out = cross_verification(state, llm=mock_llm)

    mock_llm.with_structured_output.assert_not_called()
    report = out["verification_report"]
    assert report is not None
    assert report.overall_reliability == "unverified"
    assert "no sub-queries" in report.summary.lower()
    assert "no sub-queries" in caplog.text.lower()


def test_llm_unverified_with_claims_normalized_to_low_before_cap():
    """LLM returning overall_reliability='unverified' while claims exist is normalized to 'low'."""
    sub_queries = ["Q1"]
    store = [
        _make_item("E1", "a.com", sub_queries, rank=1),
        _make_item("E2", "b.com", sub_queries, rank=2),
    ]
    llm_report = VerificationReport(
        claims=[
            Claim(
                claim="Fact",
                sub_query="Q1",
                supporting_ids=["E1", "E2"],
                contradicting_ids=[],
                status="consistent",
                note="n",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="unverified",
        summary="s",
    )
    state = {
        **create_initial_state("Q1"),
        "difficulty": "deep",
        "sub_queries": sub_queries,
        "evidence_store": store,
    }

    out = cross_verification(state, llm=_SequenceStructuredLLM([llm_report]))
    assert out["verification_report"].overall_reliability == "low"


def test_cross_verification_prompt_includes_scope_and_atomicity_rules():
    """Verify CROSS_VERIFICATION_SYSTEM_PROMPT encodes atomicity, scope, divergence, and time-period rules."""
    prompt = CROSS_VERIFICATION_SYSTEM_PROMPT
    assert "same entity, the same time period, the same scope, and the same metric" in prompt
    assert "ONE atomic, checkable fact" in prompt
    assert "Do not merge different sources' figures into a range or a list" in prompt
    assert "Never smooth conflicting numbers into one \"consistent\" claim" in prompt
    assert "different values for the same quantity" in prompt
    assert "why estimates or statistics differ" in prompt
    assert "clearly different period from the claim" in prompt


def test_cross_verification_prompt_includes_output_size_limits():
    """Verify CROSS_VERIFICATION_SYSTEM_PROMPT specifies output-size limits."""
    prompt = CROSS_VERIFICATION_SYSTEM_PROMPT
    assert "at most 8 claims" in prompt
    assert "at most 30 words" in prompt
    assert "at most 20 words" in prompt
    assert "at most 25 words" in prompt
    assert "at most 2 sentences" in prompt


def test_get_structured_llm_passes_token_and_reasoning_limits():
    """Verify get_structured_llm passes max_tokens=6000 and reasoning_effort='low' for Groq."""
    assert VERIFICATION_MAX_TOKENS == 6000
    assert VERIFICATION_REASONING_EFFORT == "low"

    with patch("research_agent.nodes.cross_verification.get_structured_llm_for_provider") as mock_factory:
        get_structured_llm()

    mock_factory.assert_called_once_with(
        "groq",
        VerificationReport,
        max_tokens=6000,
        reasoning_effort="low",
    )


def test_consistent_claim_with_empty_note_passes_validation():
    """Verify consistent claims are allowed an empty note."""
    sub_queries = ["Q1"]
    store = [
        _make_item("E1", "a.com", sub_queries, rank=1),
        _make_item("E2", "b.com", sub_queries, rank=2),
    ]
    report = VerificationReport(
        claims=[
            Claim(
                claim="Both sources agree.",
                sub_query="Q1",
                supporting_ids=["E1", "E2"],
                contradicting_ids=[],
                status="consistent",
                note="",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="high",
        summary="Consistent.",
    )
    out = cross_verification(
        {
            **create_initial_state("Q1"),
            "difficulty": "deep",
            "sub_queries": sub_queries,
            "evidence_store": store,
        },
        llm=_SequenceStructuredLLM([report]),
    )
    assert out["verification_report"].claims[0].status == "consistent"
    assert out["verification_report"].claims[0].note == ""


def test_truncation_error_triggers_shortening_retry_and_succeeds():
    """Mocked HTTP 400 truncation error retries with shortening instruction and passes on attempt 2."""
    sub_queries = ["Q1"]
    store = [_make_item("E1", "a.com", sub_queries, rank=1)]
    truncation_exc = RuntimeError(
        "Error code: 400 - {'error': {'message': 'max completion tokens reached before "
        "generating a valid document: the output was truncated to fit max_completion_tokens "
        "and is missing required content', 'code': 'json_validate_failed'}}"
    )
    valid_report = VerificationReport(
        claims=[
            Claim(
                claim="Short fact.",
                sub_query="Q1",
                supporting_ids=["E1"],
                contradicting_ids=[],
                status="single_source",
                note="",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="Short summary.",
    )
    mock_llm = _SequenceStructuredLLM([truncation_exc, valid_report])

    out = cross_verification(
        {
            **create_initial_state("Q1"),
            "difficulty": "deep",
            "sub_queries": sub_queries,
            "evidence_store": store,
        },
        llm=mock_llm,
    )

    assert len(mock_llm.calls) == 2
    retry_msg = mock_llm.calls[1][-1]["content"].lower()
    assert "truncated" in retry_msg
    assert "at most 5 claims" in retry_msg
    assert out["verification_report"].claims[0].claim == "Short fact."


def test_repeated_truncation_errors_raise_with_shortened_message():
    """Two truncation failures raise CrossVerificationError with provider error truncated to ~300 chars."""
    sub_queries = ["Q1"]
    store = [_make_item("E1", "a.com", sub_queries, rank=1)]
    long_error_msg = (
        "Error code: 400 - max completion tokens reached before generating a valid document: "
        "the output was truncated to fit max_completion_tokens and is missing required content "
        + ("X" * 500)
    )
    mock_llm = _SequenceStructuredLLM([RuntimeError(long_error_msg), RuntimeError(long_error_msg)])

    with pytest.raises(CrossVerificationError) as exc_info:
        cross_verification(
            {
                **create_initial_state("Q1"),
                "difficulty": "deep",
                "sub_queries": sub_queries,
                "evidence_store": store,
            },
            llm=mock_llm,
        )

    assert len(mock_llm.calls) == 2
    err_str = str(exc_info.value)
    error_detail = err_str.split("Error: ", 1)[1]
    assert len(error_detail) <= ERROR_MESSAGE_MAX_CHARS
    assert error_detail.endswith("...")


def test_non_truncation_provider_error_keeps_unchanged_retry():
    """Non-truncation provider errors retry once with the original prompt unchanged."""
    sub_queries = ["Q1"]
    store = [_make_item("E1", "a.com", sub_queries, rank=1)]
    mock_llm = _SequenceStructuredLLM([RuntimeError("503 Service Unavailable"), RuntimeError("503 Service Unavailable")])

    with pytest.raises(CrossVerificationError):
        cross_verification(
            {
                **create_initial_state("Q1"),
                "difficulty": "deep",
                "sub_queries": sub_queries,
                "evidence_store": store,
            },
            llm=mock_llm,
        )

    assert len(mock_llm.calls) == 2
    assert mock_llm.calls[0] == mock_llm.calls[1]


def test_sub_query_variants_canonicalized_without_mutating_llm_response():
    """'1. <sq>', '\"<sq>\"', and '- <sq>' canonicalize to supplied string without mutating raw Claim."""
    sq1 = "Overview of United States fiscal policy"
    sq2 = "Overview of Japan fiscal policy"
    sq3 = "Comparison of debt ratios"
    sub_queries = [sq1, sq2, sq3]
    store = [
        _make_item("E1", "a.com", [sq1], rank=1),
        _make_item("E2", "b.com", [sq2], rank=2),
        _make_item("E3", "c.com", [sq3], rank=3),
    ]
    raw_claim_1 = Claim(
        claim="US fiscal policy expanded.",
        sub_query=f"1. {sq1}",
        supporting_ids=["E1"],
        contradicting_ids=[],
        status="single_source",
        note="",
    )
    raw_claim_2 = Claim(
        claim="Japan fiscal policy stayed accommodative.",
        sub_query=f'"{sq2}"',
        supporting_ids=["E2"],
        contradicting_ids=[],
        status="single_source",
        note="",
    )
    raw_claim_3 = Claim(
        claim="Debt ratios differ.",
        sub_query=f"- {sq3.upper()}",
        supporting_ids=["E3"],
        contradicting_ids=[],
        status="single_source",
        note="",
    )
    raw_report = VerificationReport(
        claims=[raw_claim_1, raw_claim_2, raw_claim_3],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="Summary.",
    )

    out = cross_verification(
        {
            **create_initial_state("Compare US and Japan"),
            "difficulty": "deep",
            "sub_queries": sub_queries,
            "evidence_store": store,
        },
        llm=_SequenceStructuredLLM([raw_report]),
    )

    final_claims = out["verification_report"].claims
    assert [c.sub_query for c in final_claims] == [sq1, sq2, sq3]
    # Original Claim objects from LLM response were not mutated in-place
    assert raw_claim_1.sub_query == f"1. {sq1}"
    assert raw_claim_2.sub_query == f'"{sq2}"'
    assert raw_claim_3.sub_query == f"- {sq3.upper()}"


def test_uncovered_sub_query_with_numeric_prefix_canonicalized():
    """uncovered_sub_queries entries with a numeric prefix are canonicalized and preserved."""
    sq1 = "US policy"
    sq2 = "Japan policy"
    store = [_make_item("E1", "a.com", [sq1], rank=1)]
    llm_report = VerificationReport(
        claims=[
            Claim(
                claim="US policy fact.",
                sub_query=sq1,
                supporting_ids=["E1"],
                contradicting_ids=[],
                status="single_source",
                note="",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[f"2. {sq2}"],
        overall_reliability="low",
        summary="Summary.",
    )

    out = cross_verification(
        {
            **create_initial_state("Compare"),
            "difficulty": "deep",
            "sub_queries": [sq1, sq2],
            "evidence_store": store,
        },
        llm=_SequenceStructuredLLM([llm_report]),
    )
    assert out["verification_report"].uncovered_sub_queries == [sq2]


def test_genuinely_different_sub_query_fails_with_supplied_list_in_retry():
    """Genuinely mismatched sub_query fails validation, lists supplied sub-queries in retry, then raises."""
    sq1 = "Overview of US policy"
    sq2 = "Overview of Japan policy"
    store = [_make_item("E1", "a.com", [sq1], rank=1)]
    bad_report = VerificationReport(
        claims=[
            Claim(
                claim="Fact",
                sub_query="Completely different topic",
                supporting_ids=["E1"],
                contradicting_ids=[],
                status="single_source",
                note="",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s",
    )
    mock_llm = _SequenceStructuredLLM([bad_report, bad_report])

    with pytest.raises(CrossVerificationError):
        cross_verification(
            {
                **create_initial_state("Compare"),
                "difficulty": "deep",
                "sub_queries": [sq1, sq2],
                "evidence_store": store,
            },
            llm=mock_llm,
        )

    assert len(mock_llm.calls) == 2
    retry_msg = mock_llm.calls[1][-1]["content"]
    assert sq1 in retry_msg
    assert sq2 in retry_msg
    assert "verbatim" in retry_msg.lower()


def test_user_prompt_lists_sub_queries_quoted_without_numbering():
    """User prompt lists sub-queries wrapped in double quotes with no list numbering."""
    sq1 = "First sub-query"
    sq2 = "Second sub-query"
    store = [_make_item("E1", "a.com", [sq1], rank=1)]

    prompt = _build_user_prompt("Original query", [sq1, sq2], store)
    sub_query_section = prompt.split("Sub-queries:\n", 1)[1].split("\n\nEvidence Items:", 1)[0]
    lines = sub_query_section.splitlines()

    assert lines == [f'"{sq1}"', f'"{sq2}"']
    assert "1. " not in sub_query_section
    assert "2. " not in sub_query_section
    assert "without numbering, bullets, or quotes" in CROSS_VERIFICATION_SYSTEM_PROMPT


def test_sub_query_with_apostrophe_and_outer_quote_stripping():
    """Sub-query containing an apostrophe matches cleanly; only one outer quote pair is stripped."""
    sq = "Japan's debt policy"
    store = [_make_item("E1", "a.com", [sq], rank=1)]

    for returned in (f"1. {sq}", f'"{sq}"', f"'{sq}'"):
        report = VerificationReport(
            claims=[
                Claim(
                    claim="Debt rose.",
                    sub_query=returned,
                    supporting_ids=["E1"],
                    contradicting_ids=[],
                    status="single_source",
                    note="",
                )
            ],
            conflicts=[],
            uncovered_sub_queries=[],
            overall_reliability="medium",
            summary="s",
        )
        out = cross_verification(
            {
                **create_initial_state("Japan debt"),
                "difficulty": "deep",
                "sub_queries": [sq],
                "evidence_store": store,
            },
            llm=_SequenceStructuredLLM([report]),
        )
        assert out["verification_report"].claims[0].sub_query == sq

    # Two outer quote layers strip only once, so double-quoted input fails strictly
    double_quoted_report = VerificationReport(
        claims=[
            Claim(
                claim="Debt rose.",
                sub_query=f'""{sq}""',
                supporting_ids=["E1"],
                contradicting_ids=[],
                status="single_source",
                note="",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="medium",
        summary="s",
    )
    with pytest.raises(CrossVerificationError):
        cross_verification(
            {
                **create_initial_state("Japan debt"),
                "difficulty": "deep",
                "sub_queries": [sq],
                "evidence_store": store,
            },
            llm=_SequenceStructuredLLM([double_quoted_report, double_quoted_report]),
        )


def test_ambiguous_casefold_sub_queries_fail_loudly_without_canonicalization():
    """When two supplied sub-queries collide under casefold, canonicalization refuses and validation fails."""
    sq_a = "Japan policy"
    sq_b = "japan policy"
    store = [_make_item("E1", "a.com", [sq_a], rank=1)]
    bad_report = VerificationReport(
        claims=[
            Claim(
                claim="Fact",
                sub_query="1. Japan policy",
                supporting_ids=["E1"],
                contradicting_ids=[],
                status="single_source",
                note="",
            )
        ],
        conflicts=[],
        uncovered_sub_queries=[],
        overall_reliability="low",
        summary="s",
    )
    mock_llm = _SequenceStructuredLLM([bad_report, bad_report])

    with pytest.raises(CrossVerificationError) as exc_info:
        cross_verification(
            {
                **create_initial_state("Japan"),
                "difficulty": "deep",
                "sub_queries": [sq_a, sq_b],
                "evidence_store": store,
            },
            llm=mock_llm,
        )
    assert "'1. Japan policy'" in str(exc_info.value)
