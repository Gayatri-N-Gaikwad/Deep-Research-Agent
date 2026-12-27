"""Offline sign-off tests for Stage 7: forecasts, named organizations and answered parts."""

import json
import logging
from pathlib import Path

import pytest

from research_agent import refinement_config
from research_agent.evidence_models import Claim, EvidenceItem, VerificationReport
from research_agent.nodes.cross_verification import CROSS_VERIFICATION_SYSTEM_PROMPT, cross_verification
from research_agent.nodes.refinement_planner import refinement_planner
from research_agent.nodes.sufficiency_check import sufficiency_check
from research_agent.refinement_models import RefinementPlan, RefinementQuery
from research_agent.state import create_initial_state

FIGURES = "2024 EV share in Europe per the IEA and trackers such as BNEF and MarkLines"
REASONS = "Methods behind EV share figures"
RAW = "Why do the IEA and automotive trackers differ on Europe's 2024 EV share?"


def _claim(text, sub_query=FIGURES, ids=("E1",), status="single_source", against=(), **fields):
    return Claim(
        claim=text, sub_query=sub_query, supporting_ids=list(ids), contradicting_ids=list(against),
        status=status, note=fields.pop("note", ""), **fields,
    )


def _report(*claims, conflicts=(), rating="medium"):
    return VerificationReport(claims=list(claims), conflicts=list(conflicts), overall_reliability=rating, summary="s")


def _item(number, domain, content, title="Title", sub_queries=(FIGURES, REASONS), published_date=""):
    url = f"https://{domain}/{number}"
    return EvidenceItem(
        id=f"E{number}", url=url, normalized_url=url, domain=domain, title=title, content=content,
        matched_sub_queries=list(sub_queries), rank=number, retrieved_at="now", published_date=published_date,
    )


class _LLM:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def with_structured_output(self, _schema):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return self.responses.pop(0)


def _state(store, raw_query=RAW, sub_queries=(FIGURES, REASONS), **extra):
    return {
        **create_initial_state(raw_query), "difficulty": "deep",
        "sub_queries": list(sub_queries), "evidence_store": list(store), **extra,
    }


def _verify(claims, store, conflicts=(), **state):
    return cross_verification(
        _state(store, **state), llm=_LLM(_report(*claims, conflicts=conflicts)), selected_items=store
    )


def _quotes(**texts):
    return [{"evidence_id": eid, "text": text} for eid, text in texts.items()]


def _gate(claims, store, **state):
    return sufficiency_check(_verify(claims, store, **state), clock=lambda: 0.0)


def _types(state):
    return sorted(issue.type for issue in state["unresolved_issues"])


ACTUAL = _item(1, "iea.org", "In 2024 about one in five cars sold in Europe was electric, a 20% share.", "Global EV Outlook 2025")
FORECAST = _item(2, "iea.org", "The share in Europe could reach 25% in 2024.", "Global EV Outlook 2024 - Analysis")
BNEF_NEWS = _item(3, "cbtnews.com", "BloombergNEF put Europe's 2024 share at 20%.")
METHODS = _item(4, "a.com", "Trackers differ because some count plug-in hybrids.")
COMPARISON = _item(7, "d.com", "2024 data. Trackers differ from the IEA because some count plug-in hybrids.")
STORE = [ACTUAL, FORECAST, BNEF_NEWS, METHODS, COMPARISON]

IEA_ACTUAL = _claim("The IEA reports a 20% EV share in Europe in 2024", data_basis="actual")
IEA_FORECAST = _claim("The IEA projected a 25% EV share in Europe in 2024", ids=("E2",), data_basis="forecast")
BNEF_CLAIM = _claim("BNEF puts Europe's 2024 EV share at 20%", ids=("E3",), data_basis="actual")
REASON = _claim(
    "Trackers differ because some count plug-in hybrids", REASONS, ("E7",), answer_type="explanation",
    quotes=_quotes(E7="Trackers differ from the IEA because some count plug-in hybrids"),
)


# --- Actual and forecast ---

def test_forecast_does_not_contradict_an_actual():
    out = _verify(
        [_claim("Europe's EV share was 20% in 2024", status="contradicted", against=("E2",), data_basis="actual"),
         IEA_FORECAST, REASON],
        STORE, conflicts=["20% versus 25%"],
    )
    report = out["verification_report"]
    assert [(c.status, c.data_basis) for c in report.claims[:2]] == [
        ("single_source", "actual"), ("single_source", "forecast"),
    ]
    assert report.claims[0].contradicting_ids == []
    assert report.conflicts == []
    assert any("forecast" in w and "E2" in w for w in report.warnings)
    assert any("20% versus 25%" in w for w in report.warnings)


def test_actual_does_not_contradict_a_forecast():
    out = _verify(
        [IEA_ACTUAL, IEA_FORECAST.model_copy(update={"status": "contradicted", "contradicting_ids": ["E1"]})], STORE
    )
    assert [c.status for c in out["verification_report"].claims] == ["single_source", "single_source"]


def test_two_actuals_still_contradict_each_other():
    other = _item(5, "b.com", "Europe's share was 30% in 2024.")
    claim = _claim("Europe's EV share was 20% in 2024", status="contradicted", against=("E5",), data_basis="actual")
    report = _verify([claim], [ACTUAL, other])["verification_report"]
    assert report.claims[0].status == "contradicted"


def test_forecast_wording_overrides_an_actual_label_from_the_llm():
    claim = _claim("Europe's EV share was 25% in 2024", ids=("E2",), data_basis="actual")
    assert _verify([claim], STORE)["verification_report"].claims[0].data_basis == "forecast"


def test_forecast_does_not_corroborate_an_actual():
    news = _item(5, "b.com", "Europe's share could reach 20% in 2024.")
    claim = _claim("Europe's EV share was 20% in 2024", ids=("E1", "E5"), status="consistent", data_basis="actual")
    checked = _verify([claim], [ACTUAL, news])["verification_report"].claims[0]
    assert (checked.status, checked.supporting_ids) == ("single_source", ["E1"])


def test_unlabelled_claim_keeps_its_sources_and_contradiction():
    news = _item(5, "b.com", "Europe's share could reach 20% in 2024.")
    agreed = _claim("Europe's EV share was 20% in 2024", ids=("E1", "E5"), status="consistent")
    disputed = _claim("Europe's EV share was 20% in 2024", status="contradicted", against=("E2",))
    for claim in (agreed, disputed):
        checked = _verify([claim], [*STORE, news])["verification_report"].claims[0]
        assert (checked.status, checked.supporting_ids, checked.contradicting_ids, checked.data_basis) == (
            claim.status, claim.supporting_ids, claim.contradicting_ids, "unknown",
        )


def test_new_llm_fields_default_to_unknown_without_a_schema_default():
    claim = Claim(claim="c", sub_query="s", status="consistent", note="")
    assert (claim.data_basis, claim.answer_type) == ("unknown", "unknown")
    for bad in (None, "estimate"):
        assert Claim(claim="c", sub_query="s", status="consistent", note="", data_basis=bad, answer_type=bad) == claim
    properties = VerificationReport.model_json_schema()["$defs"]["Claim"]["properties"]
    assert "unknown" in properties["data_basis"]["enum"] and "unknown" in properties["answer_type"]["enum"]
    assert "default" not in properties["data_basis"] and "default" not in properties["answer_type"]
    assert "organization_support" not in properties


def test_first_pass_prompt_fits_the_budget_without_shortening(caplog):
    caplog.set_level(logging.INFO)
    store = [
        _item(n, f"d{n}.com", "x" * 1000, "A report title of a usual length " * 2, [sq], "2025-05-12")
        for n in range(1, refinement_config.VERIFIER_MAX_ITEMS + 1)
        for sq in [f"sub-query number {n % 3} about a topic of ordinary length"]
    ]
    names = [f"sub-query number {n} about a topic of ordinary length" for n in range(3)]
    _verify([], store, sub_queries=names)
    assert "shortened" not in caplog.text and "over budget" not in caplog.text
    assert "data_basis" in CROSS_VERIFICATION_SYSTEM_PROMPT and "answer_type" in CROSS_VERIFICATION_SYSTEM_PROMPT


# --- Domain notes ---

def test_single_domain_note_is_written_by_code():
    claim = BNEF_CLAIM.model_copy(update={"note": "Only BloombergNEF domain"})
    note = _verify([claim], STORE)["verification_report"].claims[0].note
    assert "cbtnews.com" in note and "BloombergNEF" not in note


def test_multi_domain_note_lists_the_domains_and_keeps_the_reason():
    claim = _claim("Share was 20%", ids=("E3", "E4"), note="Republished copies of one release")
    note = _verify([claim], STORE)["verification_report"].claims[0].note
    assert note == "Supported by a.com, cbtnews.com; Republished copies of one release"


# --- Gate ---

def test_complete_answer_is_sufficient_with_a_secondhand_tracker():
    out = _gate([IEA_ACTUAL.model_copy(update={"supporting_ids": ["E1", "E3"], "status": "consistent"}), BNEF_CLAIM,
                 _claim(REASON.claim, REASONS, ("E7", "E8"), "consistent", answer_type="explanation", quotes=_quotes(
                     E7="Trackers differ from the IEA because some count plug-in hybrids",
                     E8="Unlike the IEA, some trackers count hybrids",
                 ))], [*STORE, _item(8, "e.com", "2024 data. Unlike the IEA, some trackers count hybrids.")])
    assert out["stop_reason"] == "sufficient"
    bnef = out["verification_report"].claims[1]
    assert bnef.organization_support == {"BNEF": "secondhand"}


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        ([IEA_ACTUAL, REASON], "missing_organization"),
        ([BNEF_CLAIM, REASON], "missing_organization"),
        ([IEA_ACTUAL, BNEF_CLAIM, REASON.model_copy(update={"answer_type": "figure"})], "unanswered_part"),
        ([IEA_ACTUAL, BNEF_CLAIM, REASON.model_copy(update={"answer_type": "unknown"})], "unanswered_part"),
        ([IEA_FORECAST, BNEF_CLAIM.model_copy(update={"claim": "BNEF tracks EVs"}), REASON], "forecast_only"),
        ([IEA_ACTUAL, _claim("The IEA says trackers count hybrids", ids=("E4",)), BNEF_CLAIM, REASON], "misattributed_source"),
    ],
)
def test_gaps_block_sufficient_and_are_listed(claims, expected):
    out = _gate(claims, STORE)
    assert out["stop_reason"] is None
    stopped = _gate(claims, STORE, iteration_count=refinement_config.MAX_ITERATIONS)
    assert stopped["stop_reason"] == "budget_exhausted"
    assert expected in _types(stopped)


def test_organizations_added_by_the_planner_do_not_block():
    """BNEF and MarkLines appear only in the sub-query, so their absence is no gap."""
    out = _gate([IEA_ACTUAL], STORE, raw_query="What was the IEA's 2024 EV share for Europe?", sub_queries=(FIGURES,))
    assert out["stop_reason"] == "sufficient"


def test_misattributed_planner_organization_is_listed_but_does_not_block():
    store = [*STORE, _item(5, "b.com", "The share was 20% in 2024.")]
    claim = _claim("MarkLines puts the 2024 share at 20%", ids=("E4", "E5"), status="consistent", data_basis="actual")
    agreed = _claim("Europe's 2024 share was 20%", ids=("E1", "E5"), status="consistent", data_basis="actual")
    out = _gate([claim, agreed], store, raw_query="What was Europe's 2024 EV share?", sub_queries=(FIGURES,))
    assert out["stop_reason"] == "sufficient"
    assert _types(out) == ["misattributed_source", "single_source"]


@pytest.mark.parametrize(
    "raw_query",
    ["RBI और IMF के अनुसार 2024 में भारत की वृद्धि दर कितनी थी?", "RBI आणि IMF च्या मते 2024 मध्ये भारताची वाढ किती होती?"],
)
def test_hindi_and_marathi_non_ev_gap(raw_query):
    sub_query = "भारत की 2024 वृद्धि दर"
    store = [
        _item(1, "rbi.org.in", "2024 में वृद्धि दर 6.5% रही।", sub_queries=[sub_query]),
        _item(2, "news.in", "अंतरराष्ट्रीय मुद्रा कोष ने कहा कि 2024 में वृद्धि दर 6.5% रही।", sub_queries=[sub_query]),
    ]
    store.append(store[1].model_copy(update={"id": "E3", "domain": "other.in", "rank": 3}))
    rbi = _claim("आरबीआई के अनुसार 2024 में वृद्धि दर 6.5% रही", sub_query, ("E1",), data_basis="actual")
    imf = _claim("आईएमएफ के अनुसार 2024 में वृद्धि दर 6.5% रही", sub_query, ("E2", "E3"), "consistent", data_basis="actual")
    missing = _gate([rbi], store, raw_query=raw_query, sub_queries=(sub_query,), iteration_count=1)
    assert [(i.type, i.target) for i in missing["unresolved_issues"]] == [("missing_organization", "IMF")]
    complete = _gate([rbi, imf], store, raw_query=raw_query, sub_queries=(sub_query,))
    assert complete["stop_reason"] == "sufficient"
    assert complete["verification_report"].claims[1].organization_support == {"IMF": "secondhand"}


def test_forecast_question_accepts_a_forecast():
    out = _gate([_claim("The IMF projected 7% growth for 2024", "s", ("E1",), data_basis="forecast")],
                [_item(1, "imf.org", "Growth is projected to reach 7% in 2024.", sub_queries=["s"])],
                raw_query="What did the IMF forecast for 2024 growth?", sub_queries=("s",))
    assert out["stop_reason"] == "sufficient"


# --- Progress, merging and logs ---

def _second_round(first_claims, second_claims, store=STORE, **state):
    first = _gate(first_claims, store, **state)
    second = cross_verification(first, llm=_LLM(_report(*second_claims)), selected_items=store)
    return sufficiency_check({**second, "iteration_count": 1, "last_changed_count": 1}, clock=lambda: 0.0)


def test_adding_a_required_organization_is_progress_and_is_kept(caplog):
    caplog.set_level(logging.INFO)
    strong = _claim("Europe's EV share was 20% in 2024", ids=("E1", "E3"), status="consistent", data_basis="actual")
    out = _second_round([strong], [IEA_ACTUAL, BNEF_CLAIM])
    assert out["stop_reason"] == "budget_exhausted"
    texts = [c.claim for c in out["verification_report"].claims]
    assert strong.claim in texts and BNEF_CLAIM.claim in texts
    assert "missing_organization" not in _types(out)
    assert "open_requirements 2->1" in caplog.text and "improved=True" in caplog.text


def test_later_round_with_a_misattributed_claim_does_not_replace_a_clean_one():
    wrong = _claim("The IEA says trackers count hybrids", ids=("E4",))
    out = _second_round([IEA_ACTUAL, REASON], [IEA_ACTUAL, wrong, REASON])
    assert out["report_source_rounds"][FIGURES] == 0
    assert "misattributed_source" not in _types(out)


def test_resolved_contradiction_never_leaves_its_sub_query_empty():
    """Round 0 has only a contradiction; round 1 resolves it with a claim that has its own gap."""
    disputed = _claim("Trackers differ on hybrids", REASONS, ("E7",), "contradicted", ("E3",), answer_type="explanation", quotes=REASON.quotes)
    later = _claim("Trackers count hybrids and the IEA does not", REASONS, ("E7",), answer_type="explanation", quotes=REASON.quotes)
    out = _second_round([IEA_ACTUAL, disputed], [IEA_ACTUAL, later])
    assert [c.claim for c in out["verification_report"].claims if c.sub_query == REASONS] == [later.claim]
    assert out["report_source_rounds"][REASONS] == 1


def test_cli_shows_the_new_labels(capsys):
    from research_agent.main import _print_claim

    report = _verify([IEA_FORECAST, BNEF_CLAIM, _claim("The IEA counts hybrids", ids=("E4",))], STORE)["verification_report"]
    for claim in report.claims:
        _print_claim(claim, "")
    out = capsys.readouterr().out
    assert "[single_source] [primary] [forecast] The IEA projected" in out
    assert "[actual] [secondhand: BNEF] BNEF puts" in out
    assert "[misattributed: IEA] The IEA counts" in out


def test_no_progress_log_names_the_compared_metric_and_the_real_unresolved_count(caplog):
    caplog.set_level(logging.INFO)
    out = _second_round([IEA_ACTUAL], [IEA_ACTUAL])
    assert out["stop_reason"] == "no_progress"
    assert "uncovered 1->1, open_requirements 2->2, rank_sum 3->3, improved=False" in caplog.text
    assert f"unresolved={len(out['unresolved_issues'])})" in caplog.text
    assert "unresolved=0" not in caplog.text


def test_actual_replaces_a_forecast_and_the_forecast_stays_labelled():
    corroborated = IEA_FORECAST.model_copy(update={"supporting_ids": ["E2", "E5"], "status": "consistent"})
    store = [*STORE, _item(5, "b.com", "The share could reach 25% in 2024.")]
    out = _second_round([corroborated, REASON], [IEA_ACTUAL, BNEF_CLAIM, REASON], store)
    basis = {c.claim: c.data_basis for c in out["verification_report"].claims}
    assert basis[IEA_ACTUAL.claim] == "actual"
    assert basis[IEA_FORECAST.claim] == "forecast"
    assert "forecast_only" not in _types(out)


# --- Refinement queries ---

def _plan(state, *responses):
    llm = _LLM(*responses)
    return refinement_planner(state, llm=llm), llm


def test_forecast_gap_asks_for_the_next_edition_first():
    gate = _gate([IEA_FORECAST, BNEF_CLAIM.model_copy(update={"claim": "BNEF tracks EVs"}), REASON], STORE)
    out, llm = _plan(gate, RefinementPlan(queries=[]))
    assert out["refinement_plan"][0].query == "Global EV Outlook 2025, 2024 actual share"
    assert out["refinement_plan"][0].target_sub_query == FIGURES


@pytest.mark.parametrize(
    ("title", "text", "expected"),
    [
        ("World Economic Outlook 2024 | IMF", "The IMF projected 7% growth in 2024", "World Economic Outlook 2025, 2024 actual growth"),
        ("IMF note", "The IMF projected 7% growth in 2024", "IMF 2025 report, 2024 actual growth भारत की वृद्धि दर"),
    ],
)
def test_forecast_gap_works_outside_ev_topics(title, text, expected):
    sub_query = "भारत की वृद्धि दर"
    store = [_item(1, "imf.org", "Growth is projected to reach 7% in 2024.", title, [sub_query])]
    gate = _gate([_claim(text, sub_query, data_basis="forecast")], store, raw_query="IMF: India 2024", sub_queries=(sub_query,))
    assert _plan(gate)[0]["refinement_plan"][0].query == expected


def test_missing_organization_is_searched_by_name_and_the_llm_keeps_a_slot():
    gate = _gate([REASON], STORE)
    follow_up = RefinementQuery(query="ev share methodology", trigger="uncovered", target=FIGURES,
                                target_sub_query=FIGURES, strategy="reformulate", rationale="r")
    out, llm = _plan(gate, RefinementPlan(queries=[follow_up]))
    queries = [q.query for q in out["refinement_plan"]]
    assert len(queries) == 3 and queries[-1] == "ev share methodology"
    assert queries[0].startswith("IEA ") and "MarkLines" not in queries[0]
    assert queries[1].startswith("BNEF ")


def test_code_built_queries_survive_a_failed_planner_call():
    gate = _gate([REASON], STORE)
    out, _ = _plan(gate, {"bad": 1}, {"bad": 1})
    assert out["stop_reason"] is None
    assert [q.trigger for q in out["refinement_plan"]] == ["missing_organization"] * 2


# --- Sign-off scenario ---

def test_signoff_actual_forecast_and_missing_tracker():
    """About 20% is the actual, 25% a labelled forecast, and a missing tracker is never 'sufficient'."""
    claims = [
        _claim("The IEA reports a 20% EV share in Europe in 2024", status="contradicted", against=("E2",), data_basis="actual"),
        IEA_FORECAST, REASON,
    ]
    out = _gate(claims, STORE, iteration_count=1)
    basis = {c.claim: (c.status, c.data_basis) for c in out["verification_report"].claims}
    assert basis[claims[0].claim] == ("single_source", "actual")
    assert basis[IEA_FORECAST.claim] == ("single_source", "forecast")
    assert out["stop_reason"] not in (None, "sufficient")
    missing = [i for i in out["unresolved_issues"] if i.type == "missing_organization"]
    assert [i.target for i in missing] == ["automotive trackers"]
    json.dumps([i.model_dump() for i in out["unresolved_issues"]])


# --- Follow-up fixes: yearless claims, first-pass pins, attribution passages, open-issue counts ---

YEARLESS_FORECAST = _claim("The IEA projects a 25% EV share in Europe", ids=("E2",), data_basis="forecast")
BNEF_TRACKS = _claim("BNEF tracks EVs", ids=("E3",))


def test_yearless_forecast_takes_the_questions_only_year():
    out = _gate([YEARLESS_FORECAST, BNEF_TRACKS, REASON], STORE, iteration_count=1)
    issue = next(i for i in out["unresolved_issues"] if i.type == "forecast_only")
    assert (issue.sub_query, issue.target) == (FIGURES, "2024")
    assert out["verification_report"].overall_reliability == "low"


@pytest.mark.parametrize(
    ("raw_query", "text"),
    [
        ("What is the IEA's EV share for Europe?", YEARLESS_FORECAST.claim),
        ("How did the IEA's EV share change from 2023 to 2024?", YEARLESS_FORECAST.claim),
        ("What is the IEA's EV share since 2024?", YEARLESS_FORECAST.claim),
        ("What was the IEA's 2024 EV share?", "The IEA projects a 25% EV share by 2030"),
    ],
)
def test_year_is_not_borrowed_without_one_clear_year(raw_query, text):
    out = _gate([YEARLESS_FORECAST.model_copy(update={"claim": text})], STORE, raw_query=raw_query, iteration_count=1)
    assert "forecast_only" not in _types(out)


def test_only_a_labelled_actual_closes_a_yearless_forecast_gap():
    unlabelled = _claim("Trackers count 3 kinds of hybrids", ids=("E3",))
    assert "forecast_only" in _types(_gate([YEARLESS_FORECAST, unlabelled], STORE, iteration_count=1))
    actual = _claim("The IEA reports a 20% EV share in Europe", data_basis="actual")
    assert "forecast_only" not in _types(_gate([YEARLESS_FORECAST, actual], STORE, iteration_count=1))


@pytest.mark.parametrize(
    ("text", "closed"),
    [("The IEA tracks EV sales", False), ("The IEA reports that one in five cars sold was electric", True)],
)
def test_yearless_actual_needs_a_figure_to_close_a_forecast_gap(text, closed):
    out = _gate([YEARLESS_FORECAST, _claim(text, data_basis="actual")], STORE, iteration_count=1)
    assert ("forecast_only" not in _types(out)) is closed


def test_yearless_actual_is_not_contradicted_by_a_forecast():
    claim = _claim("The IEA reports a 20% EV share", status="contradicted", against=("E2",), data_basis="actual")
    assert _verify([claim], STORE)["verification_report"].claims[0].status == "single_source"


def _first_pass_prompt(store, raw_query=RAW, sub_queries=(FIGURES, REASONS)):
    llm = _LLM(_report())
    cross_verification(_state(store, raw_query, sub_queries), llm=llm)
    return llm.calls[0][1]["content"]


def test_first_pass_shows_one_source_per_user_named_organization():
    news = [_item(n, f"n{n}.com", "news") for n in range(1, 4)]
    owned = [_item(4, "iea.org", "first"), _item(5, "iea.org", "second")]
    prompt = _first_pass_prompt([*news, *owned])
    assert "[E4]" in prompt and "[E5]" not in prompt
    assert "[E4]" not in _first_pass_prompt([*news, *owned], raw_query="What was Europe's 2024 EV share?")


def test_first_pass_pins_a_report_naming_the_organization_when_its_own_site_is_absent():
    store = [*[_item(n, f"n{n}.com", "news") for n in range(1, 4)], _item(4, "b.com", "The IEA put the share at 20%.")]
    assert "[E4]" in _first_pass_prompt(store)


def test_first_pass_pins_stay_whole_within_the_item_cap_and_token_budget(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(refinement_config, "VERIFIER_PROMPT_TOKEN_BUDGET", 2600)
    names = ["alpha", "beta", "gamma"]
    store = [_item(n, f"n{n}.com", "x" * 1000, sub_queries=[names[n % 3]]) for n in range(1, 10)]
    store += [_item(10, "iea.org", "y" * 1000, sub_queries=["alpha"]), _item(11, "bnef.com", "z" * 1000, sub_queries=["beta"])]
    prompt = _first_pass_prompt(store, "IEA versus BNEF on 2024 EV share", names)
    assert prompt.count("\n[E") == refinement_config.VERIFIER_MAX_ITEMS
    assert "y" * 1000 in prompt and "z" * 1000 in prompt
    assert "shortened" in caplog.text and "still over budget" not in caplog.text


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("BNEF put Europe's 2024 share at 20%.", "secondhand"),
        ("Europe's share was 20 percent, U.S. analysts and BNEF said.", "secondhand"),
        ("Europe's 2024 share was 20%. Unrelated: BNEF hired a new CEO.", "misattributed"),
        ("BNEF hired a new CEO. Europe's 2024 share was 20%.", "misattributed"),
        ("BNEF put the share at 25%.", "misattributed"),
        ("BNEF expects 20 million sales.", "misattributed"),
        ("Share was 20% in 2024. " + "x" * 1200 + ". BNEF put it at 20%.", "misattributed"),
    ],
)
def test_secondhand_needs_the_name_and_figure_in_one_shown_passage(content, expected):
    claim = _claim("BNEF puts Europe's 2024 share at 20%", data_basis="actual")
    report = _verify([claim], [_item(1, "x.com", content)])["verification_report"]
    assert report.claims[0].organization_support == {"BNEF": expected}


def test_passage_shortened_for_the_budget_does_not_count(monkeypatch):
    monkeypatch.setattr(refinement_config, "VERIFIER_PROMPT_TOKEN_BUDGET", 1)
    item = _item(1, "x.com", "Filler text. " * 30 + "BNEF put the share at 20%.")
    report = _verify([_claim("BNEF puts the share at 20%")], [item])["verification_report"]
    assert report.claims[0].organization_support == {"BNEF": "misattributed"}


def test_open_issues_before_matches_the_unresolved_list():
    from research_agent.nodes.refinement_verification import refinement_verification

    first = _gate([IEA_ACTUAL, REASON], STORE)
    listed = _types(_gate([IEA_ACTUAL, REASON], STORE, iteration_count=1))
    out = refinement_verification(first, llm=_LLM(_report(IEA_ACTUAL, REASON)))
    assert out["refinement_history"][-1].open_issues_before == len(listed) == 2


# --- Live run of 2026-12-24: wrong attribution and false agreement led to a wrong "sufficient" ---

@pytest.mark.parametrize(
    ("text", "content", "domain", "expected"),
    [
        ("Cox Automotive reports sales of 17 million", "Sales rose to 17 million, according to Rho Motion. Cox Automotive expects more.", "x.com", "misattributed"),
        ("Gartner reported 1.2 billion units", "Units reached 1.2 billion, Omdia said. Gartner disagreed.", "x.com", "misattributed"),
        ("Gartner reported 1.2 billion units", "Gartner counted 1.2 billion units.", "x.com", "secondhand"),
        ("Gartner reported 1.2 billion units", "Units reached 1.2 billion.", "www.gartner.com", "primary"),
        ("According to Omdia, units reached 1.2 billion", "Units reached 1.2 billion.", "x.com", "misattributed"),
        ("Units reached 1.2 billion, according to Omdia", "Units reached 1.2 billion.", "x.com", "misattributed"),
    ],
)
def test_attribution_is_checked_for_any_organization(text, content, domain, expected):
    claim = _verify([_claim(text)], [_item(1, domain, content)])["verification_report"].claims[0]
    assert list(claim.organization_support.values()) == [expected]


@pytest.mark.parametrize("text", [
    "Analysts reported 1.2 billion units", "The report said 1.2 billion units shipped",
    "Global shipments reached 1.2 billion", "Sales estimates put units at 1.2 billion",
])
def test_plain_subjects_are_not_organizations(text):
    claim = _verify([_claim(text)], [_item(1, "x.com", "Units: 1.2 billion.")])["verification_report"].claims[0]
    assert claim.organization_support == {}


def test_misattributed_claim_cannot_close_a_forecast_gap():
    store = [FORECAST, _item(5, "b.com", "The 2024 share was 20%.")]
    wrong = _claim("Gartner reported a 20% share in 2024", ids=("E5",), data_basis="actual")
    assert "forecast_only" in _types(_gate([IEA_FORECAST, wrong], store, iteration_count=1))


def test_misattributed_organization_outside_the_list_blocks_when_the_user_named_it():
    store = [_item(1, "a.com", "Units reached 1.2 billion."), _item(2, "b.com", "Units reached 1.2 billion.")]
    claim = _claim("Gartner reported 1.2 billion units in 2024", "s", ("E1", "E2"), data_basis="actual")
    out = _gate([claim], store, raw_query="What did Gartner report for 2024?", sub_queries=("s",))
    assert out["stop_reason"] is None
    plan, _ = _plan(out, RefinementPlan(queries=[]))
    assert plan["refinement_plan"][0].query.startswith("Gartner ")


@pytest.mark.parametrize(
    ("second", "expected"),
    [("The IEA includes plug-in hybrids.", "single_source"), ("The IEA includes hybrids; BNEF counts cars only.", "consistent")],
)
def test_agreement_needs_every_named_organization_in_each_source(second, expected):
    store = [_item(1, "a.com", "The IEA counts BEV and PHEV; BNEF counts passenger EVs."), _item(2, "b.com", second)]
    claim = _claim("The IEA includes plug-in hybrids, while BNEF counts passenger EVs", ids=("E1", "E2"), status="consistent")
    checked = _verify([claim], store)["verification_report"].claims[0]
    assert checked.status == expected
    assert ("only a.com covers every organization" in checked.note) is (expected == "single_source")


def test_live_ev_run_no_longer_stops_as_sufficient():
    """The six claims of the live run, with the sentences their cited pages contain."""
    raw = ("Compare global electric vehicle sales estimates in 2024 from IEA and automotive trackers "
           "and explain why the numbers and European market share differ")
    iea, trackers, methods = "IEA 2024 sales", "Trackers BloombergNEF, EV-volumes and Cox Automotive 2024 sales", "Methods"
    store = [
        _item(1, "elektrikliotomobil.org", "The IEA figures include plug-in hybrids."),
        _item(2, "iea.org", "The market share could reach up to 25% in Europe in 2024."),
        _item(3, "iea.org", "Electric car sales exceeded 17 million in 2024. In Europe about one in five cars sold was electric."),
        _item(4, "axis-intelligence.com", "IEA scope: BEV and PHEV. BNEF counts only highway-capable passenger EVs. "
              "The sales estimates differ because BNEF leaves out other EVs."),
        _item(11, "fi-magazine.com", "Global EV sales jumped last year by 25% to 17 million units, according to London-based "
                                     "Rho Motion. Cox Automotive predicts they will set new records."),
        _item(12, "energymusings.substack.com", "BloombergNEF predicted that 16.9 million EVs would be sold globally."),
    ]
    claims = [
        _claim("IEA reports global electric car sales exceeded 17 million in 2024.", iea, ("E3",), data_basis="actual"),
        _claim("IEA indicates about one in five new cars sold in Europe were electric in 2024 (~20%).", iea, ("E3",), data_basis="actual"),
        _claim("IEA forecasts European EV market share could reach up to 25% in 2024.", iea, ("E2",), data_basis="forecast"),
        _claim("BloombergNEF forecast 16.9 million EVs sold globally in 2024.", trackers, ("E12",), data_basis="forecast"),
        _claim("Cox Automotive reports global EV sales jumped 25% to 17 million units in 2024.", trackers, ("E11",), data_basis="actual"),
        _claim("IEA counts both battery-electric and plug-in hybrid vehicles, while BloombergNEF counts only highway-capable "
               "passenger EVs.", methods, ("E1", "E4"), "consistent", answer_type="explanation",
               quotes=_quotes(E1="The IEA figures include plug-in hybrids", E4="BNEF counts only highway-capable passenger EVs. The sales estimates differ because BNEF leaves out other EVs")),
    ]
    out = _gate(claims, store, raw_query=raw, sub_queries=(iea, trackers, methods))
    assert out["stop_reason"] is None
    checked = out["verification_report"].claims
    assert checked[4].organization_support == {"Cox Automotive": "misattributed"}
    assert checked[5].status == "single_source"
    stopped = _gate(claims, store, raw_query=raw, sub_queries=(iea, trackers, methods), iteration_count=1)
    assert {"forecast_only", "misattributed_source"} <= set(_types(stopped))


# --- Live runs of 2026-12-25, replayed with the text the verifier was shown ---

LIVE_RUNS = Path(__file__).parent / "fixtures" / "live_runs"


def _replay(name, change=None, **extra):
    """Run the verifier and gate on a saved live run; ``change`` may edit it first."""
    run = json.loads((LIVE_RUNS / name).read_text(encoding="utf-8"))
    if change:
        change(run)
    store = [
        EvidenceItem(**item, normalized_url=item["url"], retrieved_at="now") for item in run["evidence"]
    ]
    state = _state(store, run["raw_query"], run["sub_queries"], **extra)
    verified = cross_verification(state, llm=_LLM(run["response"]), selected_items=store)
    return sufficiency_check(verified, clock=lambda: 0.0)


def with_real_quotes(run):
    """Add passages that are on the cited pages: these runs were saved before quotes were asked for."""
    quotes = {
        "IEA defines": ("E1", "chart notes define electric cars here to include both battery-electric vehicles"),
        "Methodological differences in channel": ("E2", "with IDC, Counterpoint, and Omdia all reporting different shipment results"),
    }
    for claim in run["response"]["claims"]:
        for start, (evidence_id, text) in quotes.items():
            if claim["claim"].startswith(start):
                claim["quotes"] = _quotes(**{evidence_id: f"The IEA’s {text}" if start == "IEA defines" else text})


def test_smartphone_run_lists_the_missing_full_year_figure_and_explanation():
    assert _replay("smartphones_2024.json")["stop_reason"] is None
    out = _replay("smartphones_2024.json", iteration_count=1)
    issues = {(i.type, i.target): i.detail for i in out["unresolved_issues"]}
    assert "full-year 2024 figure" in issues["missing_organization", "Counterpoint Research"]
    assert ("missing_organization", "IDC") not in issues
    assert "unanswered_part" in _types(out)
    assert any("no verified quote" in w and "channel coverage" in w for w in out["verification_warnings"])


def test_smartphone_run_searches_for_the_full_year_figure():
    out, _ = _plan(_replay("smartphones_2024.json"), RefinementPlan(queries=[]))
    assert out["refinement_plan"][0].query == (
        "Counterpoint Research 2025 report, full-year 2024 total global smartphone shipment data and market reports"
    )


def test_ev_run_keeps_its_figures_but_has_no_2024_explanation():
    out = _replay("ev_2024.json", iteration_count=1)
    assert out["stop_reason"] == "budget_exhausted"
    assert [i.type for i in out["unresolved_issues"] if i.type != "single_source"] == ["uncovered", "unanswered_part"]


def test_completed_smartphone_run_is_sufficient():
    """The new rules can be met: a full-year figure and an explanation that covers 2024."""
    def complete(run):
        by_id = {item["id"]: item for item in run["evidence"]}
        by_id["E7"]["content"] = "Counterpoint: global smartphone shipments reached 1.22 billion units in 2024."
        by_id["E1"]["content"] = "In 2024 IDC and Counterpoint differ because of channel inventory."
        by_id["E2"]["content"] = "In 2024 IDC and Counterpoint measure channel inventory differently."
        run["response"]["claims"][3]["quotes"] = _quotes(
            E1="In 2024 IDC and Counterpoint differ because of channel inventory",
            E2="In 2024 IDC and Counterpoint measure channel inventory differently",
        )
        run["response"]["claims"][2]["claim"] = "Counterpoint Research reported shipments of 1.22 billion units in 2024."
    assert _replay("smartphones_2024.json", complete)["stop_reason"] == "sufficient"


@pytest.mark.parametrize(
    ("text", "missing"),
    [
        ("The IEA reports a 20% share in 2024", False),
        ("The IEA reports that about one in five cars sold in 2024 was electric", False),
        ("The IEA reports a quarter of cars, 25%, were electric in 2024", False),
        ("The IEA reports a 20% share", False),
        ("The IEA reports a 20% share in Q3 2024", True),
        ("The IEA reports a 20% share in the first half of 2024", True),
        ("The IEA reports sales rose in 2024", True),
        ("The IEA reports a 20% share in 2023", True),
    ],
)
def test_named_organization_needs_a_full_year_figure(text, missing):
    out = _gate([_claim(text, data_basis="actual")], STORE, raw_query="What was the IEA's 2024 EV share?",
                sub_queries=(FIGURES,), iteration_count=1)
    assert ("missing_organization" in _types(out) or "uncovered" in _types(out)) is missing


@pytest.mark.parametrize(
    "raw_query",
    ["What was the IEA's EV share in Q3 2024?", "What was the IEA's EV share in 2023 and 2024?", "How does the IEA define an EV?"],
)
def test_full_year_figure_is_needed_only_when_the_question_asks_for_one_year(raw_query):
    out = _gate([_claim("The IEA reports a 20% share in Q3 2024", data_basis="actual")], STORE,
                raw_query=raw_query, sub_queries=(FIGURES,), iteration_count=1)
    assert "missing_organization" not in _types(out)


@pytest.mark.parametrize(
    ("content", "answered"),
    [
        ("Trackers differ from the IEA because some count hybrids.", False),  # no year: kept with a note only
        ("In 2024 trackers differed from the IEA because some count hybrids.", True),
        ("In 2026 trackers differ from the IEA because some count hybrids.", False),
    ],
)
def test_explanation_must_cover_the_questions_year(content, answered):
    store = [ACTUAL, FORECAST, BNEF_NEWS, _item(4, "a.com", content)]
    reason = _claim(REASON.claim, REASONS, ("E4",), answer_type="explanation", quotes=_quotes(E4=content))
    out = _gate([IEA_ACTUAL, BNEF_CLAIM, reason], store, iteration_count=1)
    assert ("unanswered_part" not in _types(out)) is answered
