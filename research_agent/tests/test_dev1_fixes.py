"""Offline tests for the first dev run: reasons without a cause, missing figures, rejected drafts."""

from langchain_core.messages import AIMessage
import pytest

from research_agent import synthesis_config
from research_agent.answer_models import AnswerDraft, AnswerSentence
from research_agent.answer_template import render_answer, template_draft
from research_agent.citation_validator import errors_by_statement
from research_agent.evidence_models import Claim, EvidenceItem, Quote, VerificationReport
from research_agent.explanation_quotes import cause_for_question, names_giving_reason
from research_agent.nodes.cross_verification import cross_verification
from research_agent.nodes.sufficiency_check import sufficiency_check
from research_agent.nodes.synthesis import synthesize
from research_agent.query_requirements import missing_measures
from research_agent.shallow_synthesis import ShallowDraft
from research_agent.statement_policy import build_statement_plan
from research_agent.tests.test_stage7_signoff import _LLM, _state

GROWTH = (
    "Compare the growth of global smartphone shipments in 2024 as reported by IDC and Counterpoint Research, "
    "and explain any difference. How many units did IDC report?"
)
PC = "Compare global PC shipments in 2024 as reported by IDC and Gartner, and explain any difference."
CARS = (
    "Compare global electric car sales in 2024 as reported by the IEA, Rho Motion and EV Volumes, and explain any "
    "difference. According to the IEA, what share of new cars sold in Europe in 2024 was electric?"
)
IDC_QUOTE = "closing the whole year with 6.1% growth and 1.24 billion shipments"
FORECAST_QUOTE = (
    "Global smartphone shipments in 2024 are expected to record a modest rebound of 3% YoY to reach 1.2 billion units"
)
NOT_FOUND = "We could not confirm an explanation for the difference."


def _item(item_id, domain, content):
    url = f"https://{domain}/{item_id}"
    return EvidenceItem(
        id=item_id, url=url, normalized_url=url, domain=domain, title="Page", content=content,
        rank=int(item_id[1:]), retrieved_at="now", matched_sub_queries=["part"], published_date="2025-02-01",
    )


def _claim(text, *ids, quotes=(), kind="figure", basis="actual"):
    return Claim(
        claim=text, sub_query="part", supporting_ids=list(ids), status="single_source", note="",
        answer_type=kind, data_basis=basis, quotes=[Quote(evidence_id=e, text=t) for e, t in quotes],
    )


def _run(question, store, *claims, **state):
    report = VerificationReport(claims=list(claims), overall_reliability="medium", summary="")
    verified = cross_verification(
        _state(store, question, ("part",), iteration_count=9, **state), llm=_LLM(report), selected_items=store
    )
    return sufficiency_check(verified, clock=lambda: 0.0)


def _answer(state):
    plan = build_statement_plan(state)
    return render_answer(plan, template_draft(plan, "en"), "en")


# --- A reason needs a quoted sentence that states a cause for the compared measure ---

@pytest.mark.parametrize(("quote", "question", "expected"), [
    ("IDC and Gartner PC shipments differ because Gartner leaves out Chromebooks", PC, True),
    ("The gap between the two trackers stems from Chromebooks, which only IDC counts", PC, True),
    ("Counting Chromebooks leads to a higher shipment total at IDC", PC, True),
    ("The difference in shipments is mainly due to different tracking techniques", PC, True),
    ("Shipment growth differs because IDC revised its figure for 2023", GROWTH, True),
    # figures, or a description of a method, are not a reason
    (IDC_QUOTE, GROWTH, False),
    (FORECAST_QUOTE, GROWTH, False),
    ("Gartner reported shipments to end users and IDC reported shipments into channel", PC, False),
    ("IDC and Gartner differ because Gartner leaves out Chromebooks", PC, True),  # names no measure
    # a cause for something else
    ("PC shipments grew in 2024 because companies replaced old machines", PC, False),
    ("IDC and Gartner revenue figures differ because Gartner uses other prices", PC, False),
    ("Shipment totals differ because Gartner leaves out Chromebooks", GROWTH, False),
    ("Market shares differ because Gartner leaves out Chromebooks", PC, False),
    # denied, doubtful or outdated
    ("The difference in shipments is not due to Chromebooks", PC, False),
    ("The difference in shipments may be due to Chromebooks", PC, False),
    ("The slight difference in shipment figures could be explained by IDC including Chromebook shipments", PC, False),
    ("One used to be able to explain the discrepancies between Gartner and IDC by the fact that Gartner reported "
     "shipments to end users and IDC reported shipments into channel", PC, False),
    # a question about one event, not about two reports
    ("Olive oil prices rose because of a drought in Spain", "Why did olive oil prices rise in 2023?", True),
    ("Olive oil exports fell because of a drought in Spain", "Why did olive oil prices rise in 2023?", False),
])
def test_only_a_stated_cause_for_the_same_measure_counts(quote, question, expected):
    assert cause_for_question(quote, question) is expected


BAD_REASON = _claim(
    "IDC\u2019s actual shipment figure (1.24 bn) is higher than Counterpoint\u2019s forecast (1.2 bn) because IDC uses "
    "measured shipments data while Counterpoint provides a forecast.",
    "E4", "E12", quotes=[("E4", IDC_QUOTE), ("E12", FORECAST_QUOTE)], kind="explanation",
)
PHONES = [
    _item("E4", "idc.com", f"Worldwide smartphone shipments grew 6.1% in 2024, {IDC_QUOTE}."),
    _item("E12", "counterpointresearch.com", f"{FORECAST_QUOTE}."),
]


def test_two_figures_are_not_a_reason():
    state = _run(GROWTH, PHONES, BAD_REASON)
    assert state["verification_report"].claims == []
    assert any("no quoted sentence states a cause" in w for w in state["verification_warnings"])
    assert NOT_FOUND in _answer(state)


def _pc_reason(claim, quote, domain="crn.com"):
    store = [_item("E1", domain, f"In 2024 {quote}.")]
    return _run(PC, store, _claim(claim, "E1", quotes=[("E1", quote)], kind="explanation"))


CAUSE = "IDC and Gartner shipments differ because Gartner leaves out Chromebooks"


def test_a_reason_is_credited_only_to_the_page_that_gives_it():
    statement = build_statement_plan(_pc_reason(f"{CAUSE}.", CAUSE)).statements[0]
    assert statement.sources == ["crn.com"]
    store = [_item("E1", "idc.com", "In 2024 IDC counts Chromebooks as PCs."), _item("E2", "crn.com", f"In 2024 {CAUSE}.")]
    reason = _claim(f"{CAUSE}.", "E1", "E2", quotes=[("E1", "IDC counts Chromebooks as PCs"), ("E2", CAUSE)], kind="explanation")
    statement = build_statement_plan(_run(PC, store, reason)).statements[0]
    assert statement.evidence_ids == ["E1", "E2"] and statement.sources == ["crn.com"]


@pytest.mark.parametrize(("text", "valid"), [
    (f"According to crn.com, {CAUSE}.", True),
    ("According to crn.com, IDC says shipments differ from Gartner because Gartner leaves out Chromebooks.", False),
    ("IDC\u2019s analysts explain that, as crn.com writes, IDC and Gartner shipments differ because Gartner leaves out Chromebooks.", False),
])
def test_the_wording_may_not_say_that_an_organization_gave_the_reason(text, valid):
    plan = build_statement_plan(_pc_reason(f"{CAUSE}.", CAUSE))
    draft = AnswerDraft(sentences=[AnswerSentence(statement_id="S1", text=text)])
    problems = errors_by_statement(draft, plan).get("S1", [])
    assert any("IDC did not give this reason" in p for p in problems) is not valid
    assert bool(problems) is not valid


def test_the_verifier_may_not_say_it_either():
    claim = "IDC says shipments differ from Gartner because Gartner leaves out Chromebooks."
    assert _pc_reason(claim, CAUSE)["verification_report"].claims == []
    quoted = "IDC says its shipments differ from Gartner because Gartner leaves out Chromebooks"
    assert len(_pc_reason(f"{quoted}.", quoted)["verification_report"].claims) == 1


@pytest.mark.parametrize(("text", "names"), [
    ("IDC says totals differ", ["IDC"]),
    ("According to the IEA, totals differ", ["IEA"]),
    ("IDC's own report explains that totals differ", ["IDC"]),
    ("IDC counts Chromebooks and Gartner does not", []),
])
def test_speakers_are_told_from_mentions(text, names):
    assert names_giving_reason(text) == names


# --- A named organization's requested figure is missing ---

SHARE = _claim("According to the IEA in 2024, about one in five new cars sold on the European market was electric.", "E1")
RHO = _claim("Rho Motion reports global electric vehicle sales exceeded 17 million units in 2024, a 25% increase.", "E2")
CAR_STORE = [
    _item("E1", "iea.org", "In 2024, one in five new cars sold on the European market was electric. Sales topped 17 million worldwide."),
    _item("E2", "rhomotion.com", "Global electric vehicle sales exceeded 17 million units in 2024, a 25% increase."),
]


def test_a_share_does_not_stand_in_for_the_global_total():
    state = _run(CARS, CAR_STORE, SHARE, RHO)
    assert {"IEA", "EV-Volumes"} == {i.target for i in state["unresolved_issues"] if i.type == "missing_organization"}
    answer = _answer(state)
    assert "We could not confirm the IEA's actual global total for 2024." in answer
    assert "Rho Motion's actual global total" not in answer


@pytest.mark.parametrize(("question", "claim", "missing"), [
    (CARS, "The IEA reported that electric car sales exceeded 17 million in 2024, one in five sold in Europe being electric.", []),
    (CARS, "The IEA reported that global electric car sales exceeded 17 million in 2024.", ["missing_share"]),
    (CARS, "The IEA reported that 3.2 million electric cars were sold in Europe in 2024, a 20% share.", ["missing_global_total"]),
    (GROWTH, "IDC reported that smartphone shipments grew 6.4% to 1.24 billion units in 2024.", []),
    (GROWTH, "IDC reported 1.24 billion smartphone shipments in 2024.", ["missing_growth"]),
    (GROWTH, "IDC reported that smartphone shipments grew 6.4% in 2024.", ["missing_total"]),
    (PC, "IDC reported 262.7 million PCs shipped worldwide in 2024, a 1% increase over 2023.", []),
    ("What did the IEA say about batteries?", "The IEA reported that batteries got cheaper.", []),
])
def test_each_figure_asked_of_an_organization_is_looked_for(question, claim, missing):
    organization = "IDC" if claim.startswith("IDC") else "IEA"
    checked = _claim(claim, "E1").model_copy(update={"organization_support": {organization: "primary"}})
    assert missing_measures([checked], question).get(organization, []) == missing


def test_a_withheld_figure_counts_as_missing():
    total = _claim("The IEA reported that global electric car sales exceeded 19 million in 2024.", "E1")
    answer = _answer(_run(CARS, CAR_STORE, SHARE, total, RHO))
    assert "19 million" not in answer
    assert "We could not confirm the IEA's actual global total for 2024." in answer


# --- Rejected drafts are saved with the answer ---

class _Provider:
    def __init__(self, *drafts):
        self.drafts = list(drafts)

    def __call__(self, _provider):
        return self

    def invoke(self, _messages, **_kwargs):
        return {"parsed": self.drafts.pop(0), "raw": AIMessage("{}"), "parsing_error": None}


def test_rejected_wording_is_saved_with_the_answer():
    state = {**_run(CARS, CAR_STORE, SHARE, RHO), "difficulty": "deep", "language": "en"}
    template = {s.statement_id: s.text for s in template_draft(build_statement_plan(state), "en").sentences}
    first = [AnswerSentence(statement_id=sid, text=text) for sid, text in template.items()]
    first[1] = first[1].model_copy(update={"text": "Rho Motion reports 18 million sales in 2024."})
    answer = synthesize(state, make_llm=_Provider(AnswerDraft(sentences=first), AnswerDraft(sentences=[
        AnswerSentence(statement_id="S2", text=template["S2"])
    ])))
    rejected, = answer.rejected_drafts
    assert (rejected.statement_id, rejected.attempt, rejected.provider) == ("S2", 1, "groq")
    assert rejected.text == "Rho Motion reports 18 million sales in 2024."
    assert any("18 million" in problem for problem in rejected.problems)
    assert "18 million" not in answer.text


def test_rejected_shallow_sentences_are_saved_with_the_answer(monkeypatch):
    monkeypatch.setattr(synthesis_config, "SYNTHESIS_ATTEMPTS", 1)
    draft = ShallowDraft.model_validate({"sentences": [{
        "text": "The IEA reports 19 million sales in 2024.",
        "quotes": [{"evidence_id": "E1", "text": "one in five new cars sold on the European market"}],
    }]})
    state = {**_state(CAR_STORE, "How many electric cars were sold in 2024?", ("part",)), "difficulty": "shallow", "language": "en"}
    rejected, = synthesize(state, make_llm=_Provider(draft)).rejected_drafts
    assert rejected.text == "The IEA reports 19 million sales in 2024." and rejected.problems
    assert rejected.quotes == ["one in five new cars sold on the European market"]
