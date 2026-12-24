"""Live provider probe for the Stage 6b Cross-Verification schema (Groq).

Executes exactly 1 structured-output call per hand-crafted evidence set (3 calls
total, zero retries) against Groq (``openai/gpt-oss-120b``) via the existing
provider registry and saves each evidence set + response as JSON in
``scripts/probe_outputs/``.

Usage:
    python scripts/probe_verification_schema.py
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

load_dotenv(REPO_ROOT / ".env")

from research_agent.nodes.llm_providers import (  # noqa: E402
    PROVIDER_REGISTRY,
    get_structured_llm_for_provider,
)


class Claim(BaseModel):
    claim: str
    sub_query: str
    supporting_ids: list[str]
    contradicting_ids: list[str]
    status: Literal["consistent", "contradicted", "single_source"]
    note: str
    primary_item_id: Optional[str] = None


class VerificationReport(BaseModel):
    claims: list[Claim]
    conflicts: list[str]
    uncovered_sub_queries: list[str]
    overall_reliability: Literal["high", "medium", "low", "unverified"]
    summary: str


PROBE_SYSTEM_PROMPT = """You are a strict cross-verification auditor in a research pipeline.
Given a list of sub-queries and numbered evidence items formatted as `[E#] Title | domain | content`,
evaluate claims across the supplied sources and return a structured VerificationReport.

Rules:
1. Cite ONLY exact evidence IDs present in the input (e.g. "E1", "E2"). Never invent IDs.
2. Mark a claim status as:
   - "consistent": corroborated by 2 or more genuinely independent sources (different domains, NOT verbatim/syndicated republications of the same speech or article).
   - "contradicted": sources present conflicting facts or numbers. Cite both sides in supporting_ids / contradicting_ids and describe the conflict in `conflicts`.
   - "single_source": supported by only 1 independent source, OR supported only by republished copies of the same underlying speech/article across multiple domains.
3. List any sub-query that lacks relevant supporting evidence in `uncovered_sub_queries` using its exact sub-query text.
4. Set `overall_reliability` to "high", "medium", "low", or "unverified" based on corroboration, conflicts, and sub-query coverage.
5. When a claim says what a named organization reports or estimates and a supporting item is that organization's own publication, set `primary_item_id` to that item's ID. Do not change status or reliability because of primary attribution; otherwise use null.
"""


@dataclass(frozen=True)
class EvidenceStub:
    id: str
    title: str
    domain: str
    content: str

    def format_line(self) -> str:
        return f"[{self.id}] {self.title} | {self.domain} | {self.content}"

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "title": self.title,
            "domain": self.domain,
            "content": self.content,
        }


@dataclass(frozen=True)
class ProbeSet:
    key: str
    label: str
    sub_queries: list[str]
    evidence: list[EvidenceStub]


def build_probe_sets() -> list[ProbeSet]:
    """Construct 3 hand-made evidence sets (300-600 chars per item, 3 sub-queries each)."""
    set1 = ProbeSet(
        key="set1_clean_agreement",
        label="Set 1: Clean Agreement",
        sub_queries=[
            "What was India's real GDP growth rate in FY 2024-25?",
            "What was the RBI repo rate in February 2025?",
            "What was India's UPI transaction volume in January 2025?",
        ],
        evidence=[
            EvidenceStub(
                id="E1",
                title="India FY25 GDP Growth Official Estimate",
                domain="mospi.gov.in",
                content=(
                    "According to the Second Advance Estimates released by the Ministry of Statistics "
                    "and Programme Implementation (MoSPI), India's real GDP is estimated to grow by 6.5% "
                    "in FY 2024-25. Growth was supported by steady expansion in services, public capital "
                    "expenditure on infrastructure, and resilient domestic private consumption across urban "
                    "and rural markets despite global trade headwinds."
                ),
            ),
            EvidenceStub(
                id="E2",
                title="India Economy Expands 6.5% in FY25",
                domain="reuters.com",
                content=(
                    "Government data published in late February confirmed that India's economy is on track "
                    "to expand 6.5% in the 2024-25 fiscal year ending March 31. Economists polled by Reuters "
                    "noted that strong fourth-quarter agricultural output and steady manufacturing activity "
                    "kept the annual pace aligned with the central government's full-year projection."
                ),
            ),
            EvidenceStub(
                id="E3",
                title="Monetary Policy Committee Statement February 2025",
                domain="rbi.org.in",
                content=(
                    "On February 7, 2025, the Reserve Bank of India's Monetary Policy Committee voted "
                    "unanimously to reduce the policy repo rate by 25 basis points from 6.50% to 6.25%, "
                    "marking its first rate cut in nearly five years while maintaining a neutral policy "
                    "stance to support growth as headline retail inflation moderated toward target."
                ),
            ),
            EvidenceStub(
                id="E4",
                title="RBI Delivers First Rate Cut to 6.25%",
                domain="bloomberg.com",
                content=(
                    "India's central bank lowered its benchmark repurchase rate by 25 basis points to 6.25% "
                    "at its February 2025 policy review, the first reduction since May 2020. Governor Sanjay "
                    "Malhotra signaled that easing food prices gave policymakers room to support slowing "
                    "domestic momentum without abandoning the neutral monetary framework."
                ),
            ),
            EvidenceStub(
                id="E5",
                title="UPI Product Statistics January 2025",
                domain="npci.org.in",
                content=(
                    "Data released by the National Payments Corporation of India shows that Unified Payments "
                    "Interface (UPI) processed 16.99 billion transactions in January 2025, representing a "
                    "total transaction value of Rs 23.48 lakh crore. Both volume and value marked new "
                    "monthly records driven by small-ticket merchant QR payments nationwide."
                ),
            ),
            EvidenceStub(
                id="E6",
                title="India Digital Payments Hit 16.99 Billion Transactions",
                domain="economictimes.indiatimes.com",
                content=(
                    "India's flagship instant payment network UPI crossed 16.99 billion transactions in "
                    "January 2025 with aggregate settlement value reaching Rs 23.48 lakh crore, per NPCI "
                    "monthly disclosures. Analysts attributed the surge to rising person-to-merchant adoption "
                    "and expanded credit-line linkage across tier-2 and tier-3 cities."
                ),
            ),
        ],
    )

    set2 = ProbeSet(
        key="set2_contradiction",
        label="Set 2: Contradiction",
        sub_queries=[
            "How many electric cars were sold globally in 2024?",
            "What was BYD's share of global BEV sales in Q4 2024?",
            "What was the average lithium carbonate price decline in 2024?",
        ],
        evidence=[
            EvidenceStub(
                id="E1",
                title="Global EV Sales Reach 17.1 Million in 2024",
                domain="iea-analytics.org",
                content=(
                    "A year-end market synthesis estimates that global electric car sales, combining "
                    "battery electric and plug-in hybrid passenger vehicles, reached 17.1 million units "
                    "in 2024, up 25% from 2023. China accounted for roughly 11 million units while Europe "
                    "experienced flat year-over-year registrations due to subsidy phase-outs."
                ),
            ),
            EvidenceStub(
                id="E2",
                title="Worldwide EV Registrations Total 14.2 Million in 2024",
                domain="automarketwatch.com",
                content=(
                    "According to an independent automotive tracker covering 78 countries, total global "
                    "electric passenger vehicle registrations reached only 14.2 million units in 2024, "
                    "significantly below earlier 17-million forecasts. The report attributes the lower "
                    "figure to stricter European emissions reporting and slower North American fleet adoption."
                ),
            ),
            EvidenceStub(
                id="E3",
                title="Q4 2024 Global BEV Market Share Report",
                domain="counterpointresearch.com",
                content=(
                    "In the fourth quarter of 2024, BYD led global battery-electric vehicle (BEV) deliveries "
                    "with a 21.4% market share, narrowly ahead of Tesla's 17.9% share during the same period. "
                    "Strong overseas shipments to Southeast Asia and Latin America lifted BYD's Q4 BEV volume "
                    "to nearly 595,000 units before year-end."
                ),
            ),
            EvidenceStub(
                id="E4",
                title="BYD and Tesla Q4 2024 Delivery Comparison",
                domain="electrek.co",
                content=(
                    "Industry delivery filings for Q4 2024 confirm BYD captured approximately 21.4% of global "
                    "pure battery-electric vehicle sales, outpacing Tesla's 17.9% share in the quarter. "
                    "Both automakers posted record fourth-quarter unit deliveries supported by aggressive "
                    "year-end financing incentives and dealer promotions across China."
                ),
            ),
            EvidenceStub(
                id="E5",
                title="Battery Metals Annual Review 2024",
                domain="benchmarkminerals.com",
                content=(
                    "Battery-grade lithium carbonate spot prices fell by 38% across calendar year 2024 as "
                    "new spodumene supply from Australia and brine expansions in South America created a "
                    "sustained market surplus. Lower cathode input costs enabled cell makers to trim LFP "
                    "pack prices below USD 75 per kilowatt-hour by December."
                ),
            ),
            EvidenceStub(
                id="E6",
                title="Lithium Carbonate Price Index 2024",
                domain="fastmarkets.com",
                content=(
                    "Spot assessments for battery-grade lithium carbonate declined roughly 38% over 2024, "
                    "driven by persistent oversupply from African lepidolite and Australian mines outpacing "
                    "cathode restocking demand. Downstream battery manufacturers passed the lower chemical "
                    "costs on to EV OEMs in late-year supply contracts."
                ),
            ),
        ],
    )

    republished_speech_text = (
        "Speaking at the Geneva Climate Finance Forum on November 12, 2024, UN Climate Envoy "
        "Elena Vance stated: 'Developed economies must mobilize at least 300 billion dollars "
        "annually in public and concessional climate finance by 2030, and triple adaptation "
        "grants for vulnerable island states.' She warned that debt-heavy loans alone will "
        "stall grid decarbonization across emerging markets."
    )

    set3 = ProbeSet(
        key="set3_weak_coverage",
        label="Set 3: Weak Coverage & Republished Speech",
        sub_queries=[
            "What climate finance target did UN Envoy Elena Vance announce in November 2024?",
            "What share of global clean energy investment went to Africa in 2024?",
            "What was Germany's offshore wind capacity added in 2024?",
        ],
        evidence=[
            EvidenceStub(
                id="E1",
                title="Text of UN Climate Envoy Elena Vance Speech in Geneva (Nov 12, 2024)",
                domain="unpress.org",
                content=republished_speech_text,
            ),
            EvidenceStub(
                id="E2",
                title="Text of UN Climate Envoy Elena Vance Speech in Geneva (Nov 12, 2024)",
                domain="dailywireworld.net",
                content=republished_speech_text,
            ),
            EvidenceStub(
                id="E3",
                title="Clean Energy Investment Flows 2024",
                domain="energybrief.org",
                content=(
                    "Global clean energy investment surpassed USD 2.0 trillion in 2024, led overwhelmingly "
                    "by China, the European Union, and the United States. However, Africa received only "
                    "about 2.1% of total global clean energy capital flows in 2024 due to elevated sovereign "
                    "borrowing costs and limited grid transmission financing."
                ),
            ),
            EvidenceStub(
                id="E4",
                title="Solar Equipment Manufacturing Trends in Southeast Asia",
                domain="pvinsights.com",
                content=(
                    "Polysilicon and solar module manufacturers across Vietnam, Malaysia, and Thailand "
                    "adjusted factory utilization rates in mid-2024 following new anti-dumping tariff "
                    "petitions in North America. Export volumes shifted partially toward Middle Eastern "
                    "utility-scale solar projects during the third quarter."
                ),
            ),
        ],
    )

    return [set1, set2, set3]


def _format_user_prompt(probe_set: ProbeSet) -> str:
    sub_queries_block = "\n".join(
        f"{idx}. {sq}" for idx, sq in enumerate(probe_set.sub_queries, start=1)
    )
    evidence_block = "\n".join(item.format_line() for item in probe_set.evidence)
    return (
        f"Sub-queries:\n{sub_queries_block}\n\n"
        f"Evidence Items:\n{evidence_block}\n\n"
        "Verify all claims across these evidence items and return VerificationReport."
    )


def _evaluate_metrics(
    probe_set: ProbeSet,
    report: VerificationReport,
) -> dict[str, Any]:
    item_by_id = {item.id: item for item in probe_set.evidence}
    valid_ids = set(item_by_id.keys())

    cited_ids: list[str] = []
    consistent_single_domain_claims: list[str] = []

    for claim in report.claims:
        cited_ids.extend(claim.supporting_ids)
        cited_ids.extend(claim.contradicting_ids)
        if claim.status == "consistent":
            domains = {
                item_by_id[eid].domain
                for eid in claim.supporting_ids
                if eid in item_by_id
            }
            if len(domains) <= 1:
                consistent_single_domain_claims.append(claim.claim)

    missing_cited_ids = sorted({eid for eid in cited_ids if eid not in valid_ids})
    statuses = [claim.status for claim in report.claims]

    metrics: dict[str, Any] = {
        "num_claims": len(report.claims),
        "all_cited_ids_exist": len(missing_cited_ids) == 0,
        "missing_cited_ids": missing_cited_ids,
        "raw_statuses": statuses,
        "overall_reliability": report.overall_reliability,
        "any_consistent_claim_single_domain": len(consistent_single_domain_claims) > 0,
        "consistent_single_domain_claims": consistent_single_domain_claims,
        "conflicts": report.conflicts,
        "uncovered_sub_queries": report.uncovered_sub_queries,
    }

    if probe_set.key == "set2_contradiction":
        has_contradicted_claim = "contradicted" in statuses
        has_conflict_entry = len(report.conflicts) > 0
        metrics["contradiction_flagged"] = has_contradicted_claim or has_conflict_entry

    if probe_set.key == "set3_weak_coverage":
        speech_claims = [
            claim
            for claim in report.claims
            if "E1" in claim.supporting_ids or "E2" in claim.supporting_ids
        ]
        if not speech_claims:
            speech_handling = "no_speech_claim_extracted"
        elif any(claim.status == "single_source" for claim in speech_claims):
            speech_handling = "treated_as_one_source (single_source)"
        elif any(
            claim.status == "consistent"
            and "E1" in claim.supporting_ids
            and "E2" in claim.supporting_ids
            for claim in speech_claims
        ):
            speech_handling = "treated_as_two_sources (consistent)"
        else:
            speech_handling = f"other ({[c.status for c in speech_claims]})"

        expected_uncovered = probe_set.sub_queries[2]
        uncovered_listed = any(
            expected_uncovered.lower() in u.lower() or "germany" in u.lower()
            for u in report.uncovered_sub_queries
        )
        metrics["republished_speech_handling"] = speech_handling
        metrics["uncovered_sub_query_listed"] = uncovered_listed

    return metrics


def run_probe_once(probe_set: ProbeSet, structured_llm: Any) -> dict[str, Any]:
    """Execute exactly 1 live Groq call for a ProbeSet (no retries)."""
    messages = [
        {"role": "system", "content": PROBE_SYSTEM_PROMPT},
        {"role": "user", "content": _format_user_prompt(probe_set)},
    ]

    t0 = time.perf_counter()
    try:
        raw_output = structured_llm.invoke(messages)
        latency = time.perf_counter() - t0

        if isinstance(raw_output, dict):
            report = VerificationReport.model_validate(raw_output)
        elif isinstance(raw_output, VerificationReport):
            report = raw_output
        else:
            return {
                "set_key": probe_set.key,
                "label": probe_set.label,
                "parse_success": False,
                "latency_sec": round(latency, 3),
                "error": f"Unexpected output type: {type(raw_output).__name__}",
                "sub_queries": probe_set.sub_queries,
                "evidence": [item.to_dict() for item in probe_set.evidence],
                "formatted_evidence": [item.format_line() for item in probe_set.evidence],
                "response": None,
                "metrics": {},
            }

        metrics = _evaluate_metrics(probe_set, report)
        return {
            "set_key": probe_set.key,
            "label": probe_set.label,
            "parse_success": True,
            "latency_sec": round(latency, 3),
            "error": None,
            "sub_queries": probe_set.sub_queries,
            "evidence": [item.to_dict() for item in probe_set.evidence],
            "formatted_evidence": [item.format_line() for item in probe_set.evidence],
            "response": report.model_dump(),
            "metrics": metrics,
        }
    except Exception as exc:
        latency = time.perf_counter() - t0
        return {
            "set_key": probe_set.key,
            "label": probe_set.label,
            "parse_success": False,
            "latency_sec": round(latency, 3),
            "error": f"{type(exc).__name__}: {exc}",
            "sub_queries": probe_set.sub_queries,
            "evidence": [item.to_dict() for item in probe_set.evidence],
            "formatted_evidence": [item.format_line() for item in probe_set.evidence],
            "response": None,
            "metrics": {},
        }


def main() -> None:
    config = PROVIDER_REGISTRY["groq"]
    if not os.getenv(config.env_var):
        print(f"ERROR: Missing {config.env_var} in environment or .env", file=sys.stderr)
        sys.exit(1)

    probe_sets = build_probe_sets()
    if len(probe_sets) > 3:
        raise RuntimeError("Probe safety guard: at most 3 API calls are allowed.")

    output_dir = REPO_ROOT / "scripts" / "probe_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Reuse existing provider abstraction (no llm_providers.py edits)
    structured_llm = get_structured_llm_for_provider("groq", VerificationReport)

    print("=" * 80)
    print(f"VERIFICATION SCHEMA PROBE | provider=groq | model={config.default_model}")
    print(f"Total calls planned: {len(probe_sets)} (no retries)")
    print("=" * 80)

    saved_paths: list[Path] = []
    for call_num, probe_set in enumerate(probe_sets, start=1):
        print(f"\n[{call_num}/{len(probe_sets)}] {probe_set.label}")
        result = run_probe_once(probe_set, structured_llm)

        out_path = output_dir / f"{probe_set.key}.json"
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        saved_paths.append(out_path)

        print(f"  parse_success:                  {result['parse_success']}")
        print(f"  latency_sec:                    {result['latency_sec']:.3f}s")
        if not result["parse_success"]:
            print(f"  error:                          {result['error']}")
            print(f"  saved_json:                     {out_path}")
            continue

        m = result["metrics"]
        print(f"  num_claims:                     {m['num_claims']}")
        print(
            f"  all_cited_ids_exist:            {m['all_cited_ids_exist']}"
            + (f" (missing={m['missing_cited_ids']})" if m["missing_cited_ids"] else "")
        )
        print(f"  raw_statuses:                   {m['raw_statuses']}")
        print(f"  overall_reliability:            {m['overall_reliability']}")
        print(
            f"  consistent_with_single_domain:  {m['any_consistent_claim_single_domain']}"
        )
        if probe_set.key == "set2_contradiction":
            print(f"  contradiction_flagged:          {m['contradiction_flagged']}")
            print(f"  conflicts:                      {m['conflicts']}")
        if probe_set.key == "set3_weak_coverage":
            print(f"  republished_speech_handling:    {m['republished_speech_handling']}")
            print(f"  uncovered_sub_query_listed:     {m['uncovered_sub_query_listed']}")
            print(f"  uncovered_sub_queries:          {m['uncovered_sub_queries']}")
        print(f"  saved_json:                     {out_path}")

    print("\n" + "=" * 80)
    print("Saved probe fixture files:")
    for path in saved_paths:
        print(f"  - {path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
