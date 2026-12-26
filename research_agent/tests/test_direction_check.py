"""Offline tests for the check that a rewording keeps the claim's direction and negation."""

import json
from pathlib import Path

import pytest

from research_agent.answer_models import AnswerDraft, StatementPlan
from research_agent.citation_validator import validate_draft
from research_agent.direction_check import direction_errors

FIXTURES = Path(__file__).parent / "fixtures"
PLAN = StatementPlan.model_validate_json((FIXTURES / "synthesis_probe_plan.json").read_text(encoding="utf-8"))
PROBES = sorted((FIXTURES / "probe_outputs").glob("synthesis_probe_*.json"))


@pytest.mark.parametrize(
    ("claim", "text"),
    [
        ("Sales exceeded 17 million", "Sales were above 17 million"),
        ("Sales exceeded 17 million", "More than 17 million were sold"),
        ("Sales exceeded 17 million", "Sales topped 17 million"),
        ("Sales exceeded 17 million", "Over 17 million were sold"),
        ("Sales rose 25%", "Sales grew by 25%"),
        ("Sales rose 25%", "Sales were up 25%"),
        ("Sales rose 25%", "There was a 25% increase in sales"),
        ("Sales rose 25%", "Sales were 25% higher than a year earlier"),  # another group, same direction
        ("A 3% decline year-on-year", "Sales fell 3% on the year"),
        ("Prices declined by 38%", "Prices dropped by 38%"),
        ("Sales missed the target", "Sales fell short of the target"),
        ("Sales fell but stayed above 3 million", "Sales declined yet remained over 3 million"),
        ("Sales did not reach 20 million", "Sales failed to reach 20 million"),
        ("Sales didn\u2019t rise", "Sales did not increase"),
        ("At most 5 million were sold", "No more than 5 million were sold"),
        ("At least 5 million were sold", "No fewer than 5 million were sold"),
        ("Sales were 17 million in 2024", "Over the year 2024, sales reached 17 million"),  # "over" is a period
        ("The firm set up 20 plants", "The firm built 20 plants"),
    ],
)
def test_good_rewordings_pass(claim, text):
    assert direction_errors(text, claim) == []


@pytest.mark.parametrize(
    ("claim", "text"),
    [
        ("Sales exceeded 17 million", "Sales fell below 17 million"),
        ("Sales exceeded 17 million", "Sales missed 17 million"),
        ("Sales exceeded 17 million", "Fewer than 17 million were sold"),
        ("Sales exceeded 17 million", "Up to 17 million were sold"),
        ("Sales rose 25%", "Sales fell 25%"),
        ("Sales rose 25%", "Sales were down 25%"),
        ("A 3% decline year-on-year", "A 3% increase year-on-year"),
        ("Sales fell but stayed above 3 million", "Sales rose, staying above 3 million"),
        ("Sales fell but stayed above 3 million", "Sales fell to below 3 million"),
        ("Sales did not rise", "Sales rose"),
        ("Sales rose", "Sales did not rise"),
        ("Sales rose", "Sales never rose"),
        ("Sales exceeded 17 million", "Sales were 17 million"),  # the direction is lost
        ("Sales were 17 million", "Sales rose to 17 million"),  # a direction is invented
        ("At least 5 million were sold", "At most 5 million were sold"),
    ],
)
def test_reversals_fail(claim, text):
    assert direction_errors(text, claim)


def test_conflict_may_use_the_direction_of_the_opposing_passage():
    claim, passage = "Sales were 17 million", "Registrations reached 14 million, below earlier forecasts"
    text = "a.com puts sales at 17 million, while b.com says 14 million, below forecasts"
    assert direction_errors(text, claim, passage) == []
    assert direction_errors(text, claim)
    assert direction_errors(text.replace("below", "above"), claim, passage)
    assert direction_errors("a.com says sales rose to 17 million, b.com says 14 million", claim, passage)
    assert direction_errors("Sales were 17 million at a.com and 14 million at b.com", "Sales rose to 17 million", passage)


def test_conflict_may_say_that_the_sources_do_not_agree():
    assert direction_errors("a.com and b.com do not agree: 17 or 14 million", "Sales were 17 million", "14 million") == []
    assert direction_errors("a.com and b.com do not agree: 17 or 14 million", "Sales were 17 million")


# --- The saved live drafts ---

def _drafts():
    for path in PROBES:
        for run in json.loads(path.read_text(encoding="utf-8"))["runs"]:
            if run["draft"]:
                yield run["provider"], AnswerDraft(**run["draft"])


def test_every_saved_live_draft_passes():
    drafts = list(_drafts())
    assert len(drafts) >= 6
    assert [(provider, errors) for provider, draft in drafts if (errors := validate_draft(draft, PLAN))] == []


def test_geminis_conflict_sentence_is_supported_only_by_its_passage():
    texts = [s.text for p, d in _drafts() if p == "gemini" for s in d.sentences if s.statement_id == "S9"]
    text = next(t for t in texts if "significantly below earlier 17-million forecasts" in t)
    conflict = next(s for s in PLAN.statements if s.id == "S9")

    def errors(new_text, plan=PLAN):
        return [e for e in validate_draft(AnswerDraft(sentences=[{"statement_id": "S9", "text": new_text}]), plan)
                if e.startswith("S9")]

    assert errors(text) == []
    assert errors(text.replace("significantly below", "significantly above"))
    without = conflict.model_copy(update={"passages": {**conflict.passages, "E102": "Registrations reached 14.2 million units in 2024."}})
    plan = PLAN.model_copy(update={"statements": [without if s.id == "S9" else s for s in PLAN.statements]})
    assert any("below" in e for e in errors(text, plan))
    assert errors(text.replace("17.1 million units", "17.1 million units, a rise"))


def test_reversed_live_draft_is_rejected_for_its_own_statement_only():
    draft = next(d for _, d in _drafts()).model_copy(deep=True)
    draft.sentences[0].text = draft.sentences[0].text.replace("exceeded", "fell below")
    errors = validate_draft(draft, PLAN)
    assert errors and all(e.startswith("S1:") for e in errors)


def test_a_sentence_may_shorten_a_longer_passage_but_not_change_it():
    passage = "Sales fell from 18 to 17 million, and exceeded 16 million."
    assert direction_errors("Sales exceeded 16 million.", passage, may_shorten=True) == []
    assert direction_errors("Sales exceeded 16 million.", passage) != []
    for changed in ("Sales were 16 million.", "Sales rose and exceeded 16 million."):
        assert direction_errors(changed, passage, may_shorten=True) != []
    assert direction_errors("Sales rose.", "Sales did not rise.", may_shorten=True) != []
