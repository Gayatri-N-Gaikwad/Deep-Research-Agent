"""Live probe: can Groq and Gemini word a statement plan so that it passes the validator?

Uses one frozen plan and the pipeline's own prompt. Without --confirm-live it only prints the
planned calls. Nothing is retried, so the planned number of calls is also the maximum.

Usage:
    python scripts/probe_synthesis_schema.py                          # print the plan, no calls
    python scripts/probe_synthesis_schema.py --confirm-live --save    # make the calls, keep results
    python scripts/probe_synthesis_schema.py --confirm-live --provider groq
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any, Optional, Sequence

from dotenv import load_dotenv

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_agent.answer_models import AnswerDraft, StatementPlan  # noqa: E402
from research_agent.citation_validator import validate_draft  # noqa: E402
from research_agent.nodes.llm_providers import PROVIDER_REGISTRY  # noqa: E402
from research_agent.nodes.rate_limited_llm import make_synthesis_llm as make_llm  # noqa: E402
from research_agent.synthesis_config import SYNTHESIS_MAX_TOKENS, SYNTHESIS_PROVIDERS  # noqa: E402
from research_agent.synthesis_prompt import build_synthesis_messages, estimate_prompt_tokens  # noqa: E402

RUNS_PER_PROVIDER = 3
WAIT_BETWEEN_ROUNDS_S = 60  # each round calls every provider once
LANGUAGE = "en"
FIXTURES_DIR = REPO_ROOT / "research_agent" / "tests" / "fixtures"
PLAN_PATH = FIXTURES_DIR / "synthesis_probe_plan.json"
OUTPUT_DIR = FIXTURES_DIR / "probe_outputs"


def load_plan() -> StatementPlan:
    """Return the frozen plan: the saved EV run plus the statements of the contradiction probe."""
    return StatementPlan.model_validate_json(PLAN_PATH.read_text(encoding="utf-8"))


def run_once(llm: Any, messages: list[dict[str, str]], plan: StatementPlan) -> dict[str, Any]:
    """Make one call and check its draft. Any failure is recorded, never raised."""
    draft: Optional[AnswerDraft] = None
    error = tokens = None
    start = time.perf_counter()
    try:
        response = llm.invoke(messages)
        tokens = response["raw"].usage_metadata
        draft = response["parsed"]
        if draft is None:
            error = f"unparsable response: {response['parsing_error']}"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return {
        "latency_s": round(time.perf_counter() - start, 2),
        "tokens": tokens,
        "error": _redact(error) if error else None,
        "draft": draft.model_dump() if draft else None,
        "validator_errors": validate_draft(draft, plan) if draft else None,
    }


def _redact(text: str) -> str:
    """Remove API keys and Groq account IDs, which error messages can contain."""
    for config in PROVIDER_REGISTRY.values():
        key = os.getenv(config.env_var)
        text = text.replace(key, "[key]") if key else text
    return re.sub(r"\borg_\w+", "[org]", text)


def print_plan(providers: Sequence[str], prompt_tokens: int) -> None:
    calls = len(providers) * RUNS_PER_PROVIDER
    print(f"Planned live calls: {calls} (no retries, so this is also the maximum)")
    for provider in providers:
        print(f"  {provider}: {RUNS_PER_PROVIDER} x {PROVIDER_REGISTRY[provider].default_model}")
    print(f"Tokens per call: about {prompt_tokens} in (estimate), at most {SYNTHESIS_MAX_TOKENS} out")
    print(f"Waiting time: {WAIT_BETWEEN_ROUNDS_S * (RUNS_PER_PROVIDER - 1)} s between rounds, plus the calls")


def print_run(run: dict[str, Any], plan: StatementPlan) -> None:
    print(f"\n== Run {run['run']}, {run['provider']}: {run['latency_s']} s, tokens {run['tokens']}")
    if run["error"]:
        print(f"  ERROR {run['error']}")
        return
    claims = {statement.id: statement.text for statement in plan.statements}
    for sentence in run["draft"]["sentences"]:
        print(f"  {sentence['statement_id']} claim: {claims.get(sentence['statement_id'], '(unknown ID)')}")
        print(f"  {' ' * len(sentence['statement_id'])} draft: {sentence['text']}")
    for error in run["validator_errors"]:
        print(f"  REJECTED {error}")


def print_summary(runs: list[dict[str, Any]], providers: Sequence[str]) -> None:
    print("\n== Summary")
    for provider in providers:
        own = [run for run in runs if run["provider"] == provider]
        parsed = [run for run in own if run["draft"]]
        valid = [run for run in parsed if not run["validator_errors"]]
        totals = [run["tokens"]["total_tokens"] for run in own if run["tokens"]]
        print(
            f"  {provider}: parsed {len(parsed)}/{len(own)}, passed the validator {len(valid)}/{len(own)}, "
            f"median {statistics.median(run['latency_s'] for run in own)} s, total tokens per call {totals}"
        )
    print("The validator cannot see every change of meaning: compare each draft with its claim by eye.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Probe the synthesis prompt on live providers.")
    parser.add_argument("--confirm-live", action="store_true", help="really make the planned calls")
    parser.add_argument("--save", action="store_true", help=f"write all runs to a new file in {OUTPUT_DIR}")
    parser.add_argument("--provider", choices=SYNTHESIS_PROVIDERS, help="probe only this provider")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    providers = [args.provider] if args.provider else list(SYNTHESIS_PROVIDERS)
    plan = load_plan()
    messages = build_synthesis_messages(plan, LANGUAGE)
    print_plan(providers, estimate_prompt_tokens(messages))
    if not args.confirm_live:
        print("No call was made. Add --confirm-live to make them.")
        return 0

    load_dotenv(REPO_ROOT / ".env")
    missing = [PROVIDER_REGISTRY[p].env_var for p in providers if not os.getenv(PROVIDER_REGISTRY[p].env_var)]
    if missing:
        print(f"Stopped before any call: {', '.join(missing)} not set.")
        return 1

    llms = {provider: make_llm(provider) for provider in providers}
    path = OUTPUT_DIR / f"synthesis_probe_{datetime.now():%Y%m%d-%H%M%S}.json"
    runs: list[dict[str, Any]] = []
    for number in range(1, RUNS_PER_PROVIDER + 1):
        if number > 1:
            print(f"\nWaiting {WAIT_BETWEEN_ROUNDS_S} s ...", flush=True)
            time.sleep(WAIT_BETWEEN_ROUNDS_S)
        for provider in providers:
            model = PROVIDER_REGISTRY[provider].default_model
            runs.append({"run": number, "provider": provider, "model": model, **run_once(llms[provider], messages, plan)})
            print_run(runs[-1], plan)
            if args.save:  # after every call, so that an interruption loses nothing
                saved = {"plan": PLAN_PATH.name, "messages": messages, "runs": runs}
                path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print_summary(runs, providers)
    print(f"Saved: {path}" if args.save else "Not saved. Use --save next time to keep the results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
