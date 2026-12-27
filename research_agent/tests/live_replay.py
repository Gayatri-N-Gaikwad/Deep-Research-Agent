"""Replay a saved two-round live run through the verifier's code checks, the gate and the policy."""

import json
from pathlib import Path

from research_agent.evidence_models import EvidenceItem
from research_agent.nodes.cross_verification import cross_verification
from research_agent.nodes.sufficiency_check import sufficiency_check
from research_agent.tests.test_stage7_signoff import _LLM, _state

LIVE_RUNS = Path(__file__).parent / "fixtures" / "live_runs"
NORWAY = "norway_germany_2024.json"
EV_SECOND, PC, PC_SECOND = "iea_rho_motion_2024_second.json", "idc_gartner_2024.json", "idc_gartner_2024_second.json"


def load_run(name):
    return json.loads((LIVE_RUNS / name).read_text(encoding="utf-8"))


def run_items(run):
    return [EvidenceItem(**item, normalized_url=item["url"], retrieved_at="now") for item in run["evidence"]]


def verify_round(run, number, *responses, state=None, items=None):
    """Verify one round with its saved response, or with the given ones; return (state, llm)."""
    items = items or run_items(run)
    if number == 0:
        items = [item for item in items if item.batch_index == 0]
    saved = run["rounds"][number]
    llm = _LLM(*(responses or [saved["response"]]))
    state = {**(state or _state(items, run["raw_query"], run["sub_queries"])), "evidence_store": items, "iteration_count": number}
    shown = [item for item in items if item.id in saved["shown_ids"]]
    return cross_verification(state, llm=llm, selected_items=shown, pinned_ids=saved["pinned_ids"]), llm


def replay_run(name, second_round=()):
    """Return the final state after both rounds."""
    run = load_run(name)
    gate = sufficiency_check(verify_round(run, 0)[0], clock=lambda: 0.0)
    return sufficiency_check(verify_round(run, 1, *second_round, state=gate)[0], clock=lambda: 0.0)
