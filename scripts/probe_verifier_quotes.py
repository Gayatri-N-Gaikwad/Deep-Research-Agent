"""Live probe: do Groq and its fallback fill the verifier's `quotes` field, and at what cost?

Uses the pipeline's own prompt, schema, limits and quote check on three cases: the second
rounds of the saved EV and PC runs, whose pages hold no usable explanation, and a small invented
control case that does hold one. Without --confirm-live it only prints the planned calls.
Nothing is retried, so the planned number of calls is also the maximum.

Usage:
    python scripts/probe_verifier_quotes.py                          # print the plan, no calls
    python scripts/probe_verifier_quotes.py --confirm-live --save    # make the calls, keep results
    python scripts/probe_verifier_quotes.py --confirm-live --provider groq
"""

import argparse
from dataclasses import dataclass
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Optional, Sequence

from dotenv import load_dotenv

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_agent import refinement_config  # noqa: E402
from research_agent.evidence_models import EvidenceItem, VerificationReport  # noqa: E402
from research_agent.explanation_quotes import gives_reason  # noqa: E402
from research_agent.nodes.llm_providers import PROVIDER_REGISTRY, get_llm_for_provider  # noqa: E402
from research_agent.redaction import redact  # noqa: E402
from research_agent.year_scope import target_years  # noqa: E402

# The package exports a function with the module's name, so the module is loaded by path.
verifier = importlib.import_module("research_agent.nodes.cross_verification")

PROVIDERS = tuple(filter(None, ("groq", refinement_config.VERIFIER_FALLBACK_PROVIDER)))
WAIT_BETWEEN_CASES_S = 60  # each case calls every provider once
FIXTURES_DIR = REPO_ROOT / "research_agent" / "tests" / "fixtures"
LIVE_CASES = {"ev": "iea_rho_motion_2024_second.json", "pc": "idc_gartner_2024.json"}
OUTPUT_DIR = FIXTURES_DIR / "probe_outputs"


@dataclass(frozen=True)
class Case:
    name: str
    raw_query: str
    sub_queries: list[str]
    items: list[EvidenceItem]
    pinned_ids: list[str]


def _item(**fields: Any) -> EvidenceItem:
    return EvidenceItem(**fields, normalized_url=fields["url"], retrieved_at="probe")


def _live_case(name: str, file_name: str) -> Case:
    run = json.loads((FIXTURES_DIR / "live_runs" / file_name).read_text(encoding="utf-8"))
    last = run["rounds"][-1]
    items = [_item(**item) for item in run["evidence"] if item["id"] in last["shown_ids"]]
    return Case(name, run["raw_query"], run["sub_queries"], items, last["pinned_ids"])


def _control_case() -> Case:
    """Invented page texts, used only here: a real reason is on the page and can be quoted."""
    pages = [
        ("E1", "iea.org", "Methodology", "The IEA counts passenger cars only, both battery electric and plug-in hybrid. "
                                         "Electric car sales exceeded 17 million in 2024."),
        ("E2", "rhomotion.com", "2024 sales", "Our totals include passenger cars and light-duty vans. "
                                              "Our total is higher than the IEA's because it also counts vans. "
                                              "Rho Motion counted 17.1 million units sold in 2024."),
    ]
    return Case(
        "control",
        "Compare global electric vehicle sales in 2024 as reported by the IEA and Rho Motion, and explain any difference.",
        ["IEA and Rho Motion global EV sales 2024", "why the IEA and Rho Motion totals differ"],
        [
            _item(id=eid, url=f"https://{domain}/probe", domain=domain, title=title, content=text, rank=rank)
            for rank, (eid, domain, title, text) in enumerate(pages, start=1)
        ],
        ["E1", "E2"],
    )


def build_cases() -> list[Case]:
    return [*(_live_case(name, file_name) for name, file_name in LIVE_CASES.items()), _control_case()]


def build_messages(case: Case) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Return the pipeline's own messages, and the content limit of any shortened item."""
    prompt, limits = verifier._build_budgeted_prompt(case.raw_query, case.sub_queries, case.items, case.pinned_ids)
    return [
        {"role": "system", "content": verifier.CROSS_VERIFICATION_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ], limits


def make_llm(provider: str) -> Any:
    """Build the verifier's client with token counts. One request per invoke: Gemini counts attempts."""
    settings: dict[str, Any] = (
        {"max_retries": 0, "reasoning_effort": verifier.VERIFICATION_REASONING_EFFORT}
        if provider == "groq" else {"max_retries": 1}
    )
    llm = get_llm_for_provider(provider, max_tokens=verifier.VERIFICATION_MAX_TOKENS, **settings)
    return llm.with_structured_output(VerificationReport, include_raw=True)


def judge(report: VerificationReport, case: Case, limits: Optional[dict[str, int]] = None) -> dict[str, Any]:
    """Run the pipeline's claim check and quote check on a parsed report."""
    items = {item.id: item for item in case.items}
    attempt = verifier._check_response(report, items, case.sub_queries)
    years = target_years([case.raw_query, *case.sub_queries])
    kept, _ = verifier._drop_unquoted_reasons(attempt.claims, items, limits or {}, case.raw_query, years)
    kept_texts = {claim.claim for claim in kept}
    return {
        "invalid_claims": attempt.retry_reasons,
        "missed_actuals": verifier._missed_actuals(attempt, items, limits or {}, case.raw_query),
        "reasons": [
            {"claim": claim.claim, "quotes": [q.model_dump() for q in claim.quotes], "kept": claim.claim in kept_texts}
            for claim in attempt.claims if gives_reason(claim, case.raw_query)
        ],
    }


def run_once(llm: Any, case: Case) -> dict[str, Any]:
    """Make one call and judge its report. Any failure is recorded, never raised."""
    messages, limits = build_messages(case)
    report: Optional[VerificationReport] = None
    error = tokens = None
    start = time.perf_counter()
    try:
        response = llm.invoke(messages)
        tokens = response["raw"].usage_metadata
        report = response["parsed"]
        if report is None:
            error = f"unparsable response: {response['parsing_error']}"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return {
        "latency_s": round(time.perf_counter() - start, 2),
        "tokens": tokens,
        "error": redact(error) if error else None,
        "report": report.model_dump() if report else None,
        "check": judge(report, case, limits) if report else None,
    }


def print_plan(providers: Sequence[str], cases: Sequence[Case]) -> None:
    print(f"Planned live calls: {len(providers) * len(cases)} (no retries, so this is also the maximum)")
    for provider in providers:
        print(f"  {provider}: {len(cases)} x {PROVIDER_REGISTRY[provider].default_model}")
    for case in cases:
        size = verifier._estimate_prompt_tokens(build_messages(case)[0][1]["content"])
        print(f"  case {case.name}: about {size} tokens in (estimate), at most {verifier.VERIFICATION_MAX_TOKENS} out")
    print(f"Waiting time: {WAIT_BETWEEN_CASES_S * (len(cases) - 1)} s between cases, plus the calls")


def print_run(run: dict[str, Any]) -> None:
    print(f"\n== Case {run['case']}, {run['provider']}: latency {run['latency_s']} s, tokens {run['tokens']}")
    if run["error"]:
        print(f"  ERROR {run['error']}")
        return
    check = run["check"]
    print(f"  claims: {len(run['report']['claims'])}, invalid: {len(check['invalid_claims'])}, "
          f"actuals to ask again about: {check['missed_actuals'] or 'none'}")
    for reason in check["reasons"]:
        print(f"  {'KEPT' if reason['kept'] else 'DROPPED'} {reason['claim']}")
        for quote in reason["quotes"]:
            print(f"    {quote['evidence_id']}: \"{quote['text']}\"")
    if not check["reasons"]:
        print("  no explanation claimed")


def print_summary(runs: Sequence[dict[str, Any]], providers: Sequence[str]) -> None:
    print("\n== Summary")
    for provider in providers:
        own = [run for run in runs if run["provider"] == provider]
        parsed = [run for run in own if run["report"]]
        reasons = [reason for run in parsed for reason in run["check"]["reasons"]]
        print(
            f"  {provider}: parsed {len(parsed)}/{len(own)}, explanations kept "
            f"{sum(reason['kept'] for reason in reasons)}/{len(reasons)}, "
            f"median latency {statistics.median(run['latency_s'] for run in own)} s, "
            f"total tokens per call {[run['tokens']['total_tokens'] for run in own if run['tokens']]}"
        )
    print("Expected: the control case keeps an explanation; ev and pc keep none unless its quotes truly show it.")
    print("Code only checks that a quote is real and about the right organization. Read each KEPT one by eye.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Probe the verifier's quote schema on live providers.")
    parser.add_argument("--confirm-live", action="store_true", help="really make the planned calls")
    parser.add_argument("--save", action="store_true", help=f"write all runs to a new file in {OUTPUT_DIR}")
    parser.add_argument("--provider", choices=PROVIDERS, help="probe only this provider")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    providers = [args.provider] if args.provider else list(PROVIDERS)
    cases = build_cases()
    print_plan(providers, cases)
    if not args.confirm_live:
        print("No call was made. Add --confirm-live to make them.")
        return 0

    load_dotenv(REPO_ROOT / ".env")
    missing = [PROVIDER_REGISTRY[p].env_var for p in providers if not os.getenv(PROVIDER_REGISTRY[p].env_var)]
    if missing:
        print(f"Stopped before any call: {', '.join(missing)} not set.")
        return 1

    llms = {provider: make_llm(provider) for provider in providers}
    path = OUTPUT_DIR / f"verifier_quotes_probe_{datetime.now():%Y%m%d-%H%M%S}.json"
    runs: list[dict[str, Any]] = []
    for number, case in enumerate(cases):
        if number:
            print(f"\nWaiting {WAIT_BETWEEN_CASES_S} s ...", flush=True)
            time.sleep(WAIT_BETWEEN_CASES_S)
        for provider in providers:
            model = PROVIDER_REGISTRY[provider].default_model
            runs.append({"case": case.name, "provider": provider, "model": model, **run_once(llms[provider], case)})
            print_run(runs[-1])
            if args.save:  # after every call, so that an interruption loses nothing
                path.write_text(redact(json.dumps({"runs": runs}, ensure_ascii=False, indent=2)) + "\n", encoding="utf-8")

    print_summary(runs, providers)
    print(f"Saved: {path}" if args.save else "Not saved. Use --save next time to keep the results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
