"""Run benchmark questions through the real pipeline, save every answer, and report the metrics.

Without --confirm-live it only prints the plan. Every question whose reference facts are not all
ticked in reference_checklist.md is refused. Each answer is saved at once, so a later run goes on
where this one stopped. The output folder must be outside the repository.

Usage:
    python scripts/run_live_evaluation.py --split dev --output D:/evaluation                    # plan only
    python scripts/run_live_evaluation.py --split dev --output D:/evaluation --confirm-live --limit 4
    python scripts/run_live_evaluation.py --split dev --output D:/evaluation --report           # no calls
"""

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterator, Optional, Sequence

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_agent import synthesis_config  # noqa: E402
from research_agent.answer_models import FinalAnswer  # noqa: E402
from research_agent.evaluation import benchmark as bench  # noqa: E402
from research_agent.evaluation.metrics import AnswerRecord, fact_log, gate_failures, record_from_state, summarize  # noqa: E402
from research_agent.graph import build_graph, get_graph_invoke_config  # noqa: E402
from research_agent.nodes.llm_providers import PROVIDER_REGISTRY  # noqa: E402
from research_agent.nodes.synthesis import synthesize  # noqa: E402
from research_agent.redaction import redact  # noqa: E402
from research_agent.run_cache import CACHE_DIR_ENV_VAR  # noqa: E402
from research_agent.state import create_initial_state  # noqa: E402

WAIT_BETWEEN_QUERIES_S = 60  # the providers' limits are per minute
MAX_FAILURES_IN_A_ROW = 3  # most likely a used-up quota
MOST_SEARCHES = {"direct": 1, "shallow": 1, "deep": 6}  # a direct question can fall back to a search
GRADED_ANSWERS = 15
_KEYS = ("GROQ_API_KEY", "GOOGLE_API_KEY", "NVIDIA_API_KEY", "TAVILY_API_KEY")


class Stop(RuntimeError):
    """The run cannot start; the message says why."""


def missing_keys() -> list[str]:
    needed = {config.env_var for config in PROVIDER_REGISTRY.values()} & set(_KEYS) | {"TAVILY_API_KEY"}
    return sorted(name for name in needed if not os.getenv(name))


def load_answers(folder: Path, version: str) -> dict[str, dict[str, Any]]:
    """Return the saved answers by question. Those of another benchmark version stop the run."""
    saved = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted((folder / "answers").glob("*.json"))}
    other = [name for name, answer in saved.items() if answer["benchmark_version"] != version]
    if other:
        raise Stop(f"{folder} has answers of another benchmark version ({', '.join(other)}). Use a new folder.")
    return saved


@contextmanager
def _environment(name: str, value: str) -> Iterator[None]:
    before = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if before is None:
            del os.environ[name]
        else:
            os.environ[name] = before


def answer_query(app: Any, query: bench.Query, folder: Path) -> tuple[AnswerRecord, dict[str, Any]]:
    """Run one question. Its own cache folder keeps the raw search results and prevents reuse."""
    cache = folder / "raw" / f"{query.id}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    with _environment(CACHE_DIR_ENV_VAR, str(cache)), get_usage_metadata_callback() as usage:
        started = time.perf_counter()
        state = app.invoke(create_initial_state(query.query), config=get_graph_invoke_config())
        latency = time.perf_counter() - started
    record = record_from_state(
        query.id, state, latency_s=round(latency, 1),
        searches=len(list(cache.glob("search-*.json"))),  # one file per search, whichever round it was in
        tokens=sum(model["total_tokens"] for model in usage.usage_metadata.values()) or None,
    )
    return record, state


def template_version(state: dict[str, Any]) -> Optional[FinalAnswer]:
    """Return the deep answer as the template alone words it, to compare with the LLM. Makes no call."""
    if state["difficulty"] != "deep":
        return None
    before = synthesis_config.SYNTHESIS_TEMPLATE_ONLY
    synthesis_config.SYNTHESIS_TEMPLATE_ONLY = True
    try:
        return synthesize(state)
    finally:
        synthesis_config.SYNTHESIS_TEMPLATE_ONLY = before


def _save(path: Path, value: Any) -> None:
    def plain(item: Any) -> Any:
        if isinstance(item, BaseModel):
            return item.model_dump()
        raise TypeError(f"cannot save {type(item).__name__}")

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(redact(json.dumps(value, ensure_ascii=False, indent=1, default=plain)), encoding="utf-8")
    partial.replace(path)


def run(queries: Sequence[bench.Query], folder: Path, version: str, app: Any, sleep: Callable[[float], None]) -> int:
    """Answer the questions and save each one. Return the number that failed."""
    failed = in_a_row = 0
    for number, query in enumerate(queries):
        if number:
            print(f"Waiting {WAIT_BETWEEN_QUERIES_S} s ...", flush=True)
            sleep(WAIT_BETWEEN_QUERIES_S)
        print(f"{query.id}: {query.query}", flush=True)
        try:
            record, state = answer_query(app, query, folder)
            _save(folder / "answers" / f"{query.id}.json", {
                "benchmark_version": version, "record": record, "facts": fact_log(record, query),
                "template_final": template_version(state), "state": state,
            })
            print(f"  {record.final.route}, {record.latency_s} s, {record.searches} searches, {record.tokens} tokens")
            for row in _fact_rows(record, query):
                print(f"  {row}")
            in_a_row = 0
        except Exception as exc:
            failed, in_a_row = failed + 1, in_a_row + 1
            message = redact(f"{query.id}: {type(exc).__name__}: {exc}")
            print(f"  FAILED {message}")
            with (folder / "failures.log").open("a", encoding="utf-8") as log:
                log.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}\n")
            if in_a_row == MAX_FAILURES_IN_A_ROW:
                print("Stopped: three failures in a row. Run the same command later to go on.")
                break
    return failed


def write_report(saved: dict[str, dict[str, Any]], queries: dict[str, bench.Query], folder: Path, split: str) -> None:
    """Write the metrics, and a grading sheet unless one exists already."""
    records = [AnswerRecord.model_validate(saved[name]["record"]) for name in queries if name in saved]
    lines = [f"# Evaluation, {split} questions: {len(records)} of {len(queries)} answered\n"]
    lines += _table(summarize(records, queries))
    lines += ["\nRates are shares; must_not_claim counts violations. A dash means there was nothing to count.",
              "\n## Gates\n", *(f"- MISSED {text}" for text in gate_failures(records, queries) or ["none"])]
    deep = [record for record in records if saved[record.query_id]["template_final"]]
    if deep:
        template = [r.model_copy(update={"final": FinalAnswer.model_validate(saved[r.query_id]["template_final"])}) for r in deep]
        lines += ["\n## Deep answers: as given, and worded by the template alone\n"]
        lines += _table({"as given": summarize(deep, queries)["all"], "template only": summarize(template, queries)["all"]})
    lines += ["\n## Which value each answer matched\n", "| question | fact | | value | released | source |", "|---|---|---|---|---|---|"]
    lines += [row for record in records for row in _fact_rows(record, queries[record.query_id])]
    (folder / f"report_{split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {folder / f'report_{split}.md'}")

    sheet = folder / f"grading_{split}.md"
    if sheet.exists():
        print(f"Kept {sheet}, because it may hold your grades.")
    else:
        sheet.write_text(grading_sheet(records, queries), encoding="utf-8")
        print(f"Wrote {sheet}")


def _fact_rows(record: AnswerRecord, query: bench.Query) -> list[str]:
    return [
        f"| {query.id} | {entry.fact_id} | {'found' if entry.found else 'NOT FOUND'} | {entry.value or ('the only one' if entry.found else '-')} | "
        f"{entry.released or '-'} | {'NOT OFFICIAL: ' if entry.official is False else ''}{entry.source or '-'} |"
        for entry in fact_log(record, query)
    ]


def _table(summary: dict[str, dict[str, Optional[float]]]) -> list[str]:
    columns = list(summary)
    rows = [f"| | {' | '.join(columns)} |", f"|---|{'---|' * len(columns)}"]
    for name in summary[columns[0]]:
        values = (summary[column][name] for column in columns)
        rows.append(f"| {name} | {' | '.join('-' if v is None else f'{v:.2f}'.removesuffix('.00') for v in values)} |")
    return rows


def grading_sheet(records: Sequence[AnswerRecord], queries: dict[str, bench.Query]) -> str:
    """Return up to 15 answers to grade by hand, deep ones first, then shallow and direct."""
    order = {"deep": 0, "shallow": 1, "direct": 2}
    chosen = sorted(records, key=lambda record: order[queries[record.query_id].route])[:GRADED_ANSWERS]
    parts = ["# Grade these answers by hand\n\nTick what is true. Leave a box empty if it is not, and say why.\n"]
    for record in chosen:
        sources = "\n".join(f"- {eid}: {c.title} <{c.url}>" for eid, c in record.final.citations.items()) or "- none"
        caveats = "\n".join(f"- {text}" for text in record.final.caveats) or "- none"
        parts.append(
            f"## {record.query_id}: {queries[record.query_id].query}\n\n{record.final.text}\n\nConfidence: {record.final.confidence}\n\n"
            f"Caveats:\n{caveats}\n\nSources:\n{sources}\n\n"
            "- [ ] Correct\n- [ ] Supported by its sources\n- [ ] As careful as it should be\n- Comment:\n"
        )
    return "\n".join(parts)


def main(
    argv: Optional[Sequence[str]] = None,
    build_app: Callable[[], Any] = build_graph,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    parser = argparse.ArgumentParser(description="Run the benchmark on the live pipeline.")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="folder for the answers, outside the repository")
    parser.add_argument("--limit", type=int, help="answer at most this many questions now")
    parser.add_argument("--confirm-live", action="store_true", help="really make the calls")
    parser.add_argument("--tuning-finished", action="store_true", help="needed for the test split, which is run once at the end")
    parser.add_argument("--report", action="store_true", help="only write the report and grading sheet; makes no call")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        return _main(args, build_app, sleep)
    except (Stop, bench.UnverifiedFactsError) as exc:
        print(f"Stopped before any call: {exc}")
        return 1


def _main(args: argparse.Namespace, build_app: Callable[[], Any], sleep: Callable[[float], None]) -> int:
    folder = args.output.resolve()
    if folder.is_relative_to(REPO_ROOT):
        raise Stop(f"the output folder must be outside the repository: {folder}")
    benchmark = bench.load_benchmark()
    queries = {query.id: query for query in benchmark.queries if query.split == args.split}
    saved = load_answers(folder, benchmark.version)
    verified = bench.verified_facts(benchmark)

    if args.report:
        answered = {name: query for name, query in queries.items() if name in saved}
        if not answered:
            raise Stop(f"no {args.split} answers in {folder}")
        bench.require_verified(list(answered.values()), verified)
        write_report(saved, queries, folder, args.split)
        return 0

    todo = [query for query in queries.values() if query.id not in saved][:args.limit]
    print(f"{args.split}: {len(queries)} questions, {len(queries.keys() & saved.keys())} already answered, {len(todo)} to run now")
    print(f"At most {sum(MOST_SEARCHES[query.route] for query in todo)} Tavily searches if every question takes its expected route.")
    if not args.confirm_live:
        unticked = {fact.id for query in todo for fact in query.facts} - verified
        print(f"Reference facts not ticked yet: {len(unticked)}")
        print("No call was made. Add --confirm-live to run them.")
        return 0

    if args.split == "test" and not args.tuning_finished:
        raise Stop("the test questions are for one run after all tuning. Add --tuning-finished if that is now.")
    bench.require_verified(todo, verified)
    load_dotenv(REPO_ROOT / ".env")
    if missing_keys():
        raise Stop(f"{', '.join(missing_keys())} not set")
    folder.mkdir(parents=True, exist_ok=True)
    failed = run(todo, folder, benchmark.version, build_app(), sleep)
    print(f"Done. {failed} failed. Add --report for the metrics.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
