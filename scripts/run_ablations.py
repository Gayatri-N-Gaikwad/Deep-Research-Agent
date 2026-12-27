"""Compare rankings, and the refinement loop on and off, over the saved runs of run_live_evaluation.py.

Nothing is called and no model is loaded: the saved ranks and reports are reused.

- Ranking: the first-round pages of each deep run, reordered. The pages stay the same, so this
  cannot show what another search would have found.
- Loop: the first-round report against the final one, both worded by the template and both
  judged by today's rules, because older runs were saved by older code.

Usage:
    python scripts/run_ablations.py --split test --output D:/evaluation    # writes ablations_test.md there
"""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
import sys
from typing import Any, Callable, Optional, Sequence

from pydantic import TypeAdapter

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_agent.evaluation import benchmark as bench  # noqa: E402
from research_agent.evaluation.metrics import fact_log, record_from_state  # noqa: E402
from research_agent.nodes.evidence_store import evidence_store_node  # noqa: E402
from research_agent.nodes.hybrid_retrieval import RRF_K  # noqa: E402
from research_agent.nodes.sufficiency_check import finalize_refinement_stop, sufficiency_check  # noqa: E402
from research_agent.state import ResearchState  # noqa: E402
from scripts.run_live_evaluation import Stop, load_answers, template_version  # noqa: E402

Pages = list[dict[str, Any]]
TOPS = (3, 5, 10)
STATUSES = ("consistent", "single_source", "contradicted")


# --- Ranking ---

def _hybrid(k: int, pages: Pages) -> Pages:
    """Order pages as hybrid_retrieval does with this k."""
    def key(page: dict[str, Any]) -> tuple[float, float, float]:
        fused = 1.0 / (k + page["bm25_rank"]) + 1.0 / (k + page["semantic_rank"])
        return fused, page["semantic_score"], page["bm25_score"]
    return sorted(pages, key=key, reverse=True)


RANKINGS: dict[str, Callable[[Pages], Pages]] = {
    "BM25": lambda pages: sorted(pages, key=lambda page: page["bm25_rank"]),
    "semantic": lambda pages: sorted(pages, key=lambda page: page["semantic_rank"]),
    **{f"hybrid k={k}": partial(_hybrid, k) for k in (20, 60, 100)},
}


def first_rank(fact: bench.Fact, pages: Pages) -> Optional[int]:
    """Return the place of the first page with a line that states the fact, or None."""
    for place, page in enumerate(pages, start=1):
        if any(bench.states(fact, line) for line in f"{page['title']}\n{page['content']}".splitlines()):
            return place
    return None


def rank_scores(ranks: Sequence[Optional[int]]) -> dict[str, Optional[float]]:
    """Score one ranking. A fact that no page states says nothing about the order, so it is left out."""
    known = [rank for rank in ranks if rank is not None]
    share = lambda values: sum(values) / len(known) if known else None  # noqa: E731
    return {
        "facts ranked": len(known),
        **{f"top {n}": share([rank <= n for rank in known]) for n in TOPS},
        "mean 1/rank": share([1 / rank for rank in known]),
    }


# --- Loop on and off ---

def load_state(saved: dict[str, Any]) -> ResearchState:
    """Return the saved state with its models and round numbers restored."""
    return TypeAdapter(ResearchState).validate_python(saved)


def first_round(state: ResearchState) -> ResearchState:
    """Return the state as it would have been had the run stopped after its first report."""
    start = {
        **state, "iteration_count": 0, "evidence_store": [], "verification_report": state["reports_by_round"][0],
        "reports_by_round": {}, "refinement_history": [], "carried_conflicts": [], "unresolved_issues": [],
        "llm_ratings_by_round": {}, "llm_reliability_rating": state["llm_ratings_by_round"].get(0),
        "trigger_fingerprints": [], "last_changed_count": None, "loop_started_at": None, "stop_reason": None,
    }
    # The saved store may hold second-round text on first-round pages, so it is built again.
    start = evidence_store_node(start, clock=lambda: "saved run")
    judged = sufficiency_check(start, clock=lambda: 0.0)
    return judged if judged["stop_reason"] else finalize_refinement_stop(judged, "budget_exhausted")


def loop_sides(state: ResearchState) -> tuple[ResearchState, ResearchState]:
    """Return the run without and with its second round, with the issues of both counted by today's rules."""
    return first_round(state), finalize_refinement_stop(state, state["stop_reason"])


def _side(state: ResearchState, query: bench.Query) -> dict[str, Any]:
    record = record_from_state(query.id, {**state, "final_answer": template_version(state)})
    statuses = Counter(claim.status for claim in state["verification_report"].claims)
    return {
        "facts": {entry.fact_id for entry in fact_log(record, query) if entry.found},
        "issues": len(state["unresolved_issues"]),
        **{status: statuses[status] for status in STATUSES},
    }


# --- What the saved runs hold ---

def missing(state: ResearchState) -> list[str]:
    """Return what a saved deep run lacks for the two comparisons."""
    problems = []
    pages, reports = state.get("ranked_evidence") or [], state.get("reports_by_round") or {}
    if not pages:
        problems.append("no ranked pages")
    elif [page["rank"] for page in _hybrid(RRF_K, pages)] != list(range(1, len(pages) + 1)):
        problems.append(f"the saved order is not what hybrid k={RRF_K} gives")
    if 0 not in reports:
        problems.append("no first-round report")
    if state.get("iteration_count") and state["iteration_count"] not in reports:
        problems.append("no second-round report")
    if not problems:
        saved = [(item.id, item.normalized_url) for item in state["evidence_store"] if item.batch_index == 0]
        if [(item.id, item.normalized_url) for item in first_round(state)["evidence_store"]] != saved:
            problems.append("the first-round pages cannot be rebuilt with the same IDs")
    return problems


# --- Report ---

def _load_deep(saved: dict[str, Any]) -> tuple[Optional[ResearchState], list[str]]:
    """Return the state and what it lacks; the state is None when it cannot be read."""
    raw = saved["state"]
    if any("bm25_rank" not in page or "semantic_rank" not in page for page in raw.get("ranked_evidence") or []):
        return None, ["a page has no BM25 or semantic rank"]
    state = load_state(raw)
    return state, missing(state)


def _cell(value: Any) -> str:
    return "-" if value is None else f"{value:.2f}" if isinstance(value, float) else str(value)


def _ranking_lines(runs: dict[str, ResearchState], queries: dict[str, bench.Query]) -> list[str]:
    facts = [(name, fact) for name in runs for fact in queries[name].facts]
    ranks = {mode: [first_rank(fact, order(runs[name]["ranked_evidence"])) for name, fact in facts] for mode, order in RANKINGS.items()}
    lines = [
        "\n## 1. Ranking\n",
        f"{len(runs)} deep runs, {sum(len(state['ranked_evidence']) for state in runs.values())} first-round pages. A fact counts at the first page with a",
        "line that states it. Facts that no page states are left out, because no order can bring them up.\n",
        f"| ranking | {' | '.join(rank_scores([]))} |", f"|---|{'---|' * len(rank_scores([]))}",
    ]
    lines += [f"| {mode} | {' | '.join(map(_cell, rank_scores(places).values()))} |" for mode, places in ranks.items()]
    default = RANKINGS[f"hybrid k={RRF_K}"]
    for k in (20, 100):
        order = RANKINGS[f"hybrid k={k}"]
        moved = sum(order(state["ranked_evidence"]) != default(state["ranked_evidence"]) for state in runs.values())
        lines.append(f"\nk={k} orders the pages of {moved} of {len(runs)} runs differently from the pipeline's k={RRF_K}.")
    lines += ["\nPlace of the first page that states each fact (a dash: no page does):\n",
              f"| question | fact | pages | {' | '.join(RANKINGS)} |", f"|---|---|---|{'---|' * len(RANKINGS)}"]
    lines += [
        f"| {name} | {fact.id} | {len(runs[name]['ranked_evidence'])} | {' | '.join(_cell(ranks[mode][n]) for mode in RANKINGS)} |"
        for n, (name, fact) in enumerate(facts)
    ]
    return lines


def _loop_lines(runs: dict[str, ResearchState], queries: dict[str, bench.Query]) -> list[str]:
    looped = {name: state for name, state in runs.items() if state["iteration_count"]}
    lines = [
        "\n## 2. Loop off and on\n",
        "Each cell gives the first-round report, then the final one. Both are worded by the template.\n",
        f"| question | facts found | unresolved issues | {' | '.join(STATUSES)} | facts gained | facts lost |", f"|---|{'---|' * (len(STATUSES) + 4)}",
    ]
    totals: Counter = Counter()
    for name, state in looped.items():
        query = queries[name]
        off, on = (_side(side, query) for side in loop_sides(state))
        gained, lost = on["facts"] - off["facts"], off["facts"] - on["facts"]
        counts = {key: (len(off[key]), len(on[key])) if key == "facts" else (off[key], on[key]) for key in ("facts", "issues", *STATUSES)}
        for key, (before, after) in counts.items():
            totals[key, 0] += before
            totals[key, 1] += after
        totals["known"] += len(query.facts)
        cells = [f"{a} → {b}" + (f" of {len(query.facts)}" if key == "facts" else "") for key, (a, b) in counts.items()]
        lines.append(f"| {name} | {' | '.join(cells)} | {', '.join(sorted(gained)) or '-'} | {', '.join(sorted(lost)) or '-'} |")
        totals["gained"] += len(gained)
        totals["lost"] += len(lost)
    cells = [f"{totals[key, 0]} → {totals[key, 1]}" + (f" of {totals['known']}" if key == "facts" else "") for key in ("facts", "issues", *STATUSES)]
    lines.append(f"| **total, {len(looped)} runs** | {' | '.join(cells)} | {totals['gained']} | {totals['lost']} |")
    single = [f"{name} ({state['stop_reason']})" for name, state in runs.items() if name not in looped]
    lines.append(f"\nNo second round, so nothing to compare: {', '.join(single) or 'none'}.")
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline comparisons over saved evaluation runs. Makes no call.")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="folder that run_live_evaluation.py wrote")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        return _main(args.output.resolve(), args.split)
    except (Stop, bench.UnverifiedFactsError) as exc:
        print(f"Stopped: {exc}")
        return 1


def _main(folder: Path, split: str) -> int:
    if folder.is_relative_to(REPO_ROOT):
        raise Stop(f"the output folder must be outside the repository: {folder}")
    benchmark = bench.load_benchmark()
    saved = load_answers(folder, benchmark.version)
    queries = {query.id: query for query in benchmark.queries if query.split == split and query.id in saved}
    if not queries:
        raise Stop(f"no {split} answers in {folder}")
    bench.require_verified(list(queries.values()), bench.verified_facts(benchmark))

    runs, unusable = {}, []
    for name in queries:
        if saved[name]["state"]["difficulty"] == "deep":
            state, problems = _load_deep(saved[name])
            if problems:
                unusable.append(f"- {name}: {'; '.join(problems)}")
            else:
                runs[name] = state
    others = [f"{name} ({saved[name]['state']['difficulty']})" for name in queries if saved[name]["state"]["difficulty"] != "deep"]
    lines = [
        f"# Offline comparisons, {split} questions, {folder.name}\n",
        f"{len(runs)} deep runs hold everything both comparisons need.",
        f"\nDeep runs left out because something is missing:{'' if unusable else ' none.'}", *unusable,
        f"\nNot compared, because only deep runs rank pages and loop: {', '.join(others) or 'none'}.",
        *_ranking_lines(runs, queries), *_loop_lines(runs, queries),
    ]
    report = folder / f"ablations_{split}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join([f"Wrote {report}", *(f"NOT USED {line[2:]}" for line in unusable)]))
    return 1 if unusable else 0


if __name__ == "__main__":
    sys.exit(main())
