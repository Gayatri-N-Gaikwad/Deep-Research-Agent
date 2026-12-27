"""Decide in code what a deep answer may say about each claim, and how firmly.

Every check uses the claim's own fields and cited evidence. Warning texts are never read:
they do not reliably say which claim they mean. LLM prose other than claim texts (notes,
conflicts, summaries) never enters the plan.
"""

import re
from typing import Optional, Sequence

from research_agent.answer_models import Caveat, Confidence, Statement, StatementPlan
from research_agent.comparability import forecasts_differ, measures_differ, metrics_in
from research_agent.comparison import asks_same_comparison, claim_sides, compare, figure_sentence, is_comparison, question_sides
from research_agent.data_basis import claim_years, publication_date, split_sentences
from research_agent.electric_wording import electric_kind, kind_in_sources, with_source_wording
from research_agent.evidence_models import Claim, EvidenceItem, VerificationReport
from research_agent.explanation_quotes import cause_ids, gives_reason, quote_period
from research_agent.figures import figures_in, missing_figures, same_figure
from research_agent.indic_text import DEVANAGARI, fold
from research_agent.measures import kinds_given
from research_agent.nodes.cross_verification import (
    _NO_CONTRADICTING_NOTE,
    _check_explanation_periods,
    _unsupported_organizations,
)
from research_agent.nodes.sufficiency_check import normalize_sub_query
from research_agent.organization_config import (
    ORGANIZATION_CATEGORIES,
    ORGANIZATION_DOMAINS,
    attributed_organizations,
    is_own_site,
    organization_owns_domain,
)
from research_agent.query_requirements import _figure_claims, _present_organizations, missing_measures, query_requirements
from research_agent.refinement_models import UnresolvedIssue
from research_agent.source_origins import count_figure_origins
from research_agent.source_tiers import SourceTier, source_tier
from research_agent.state import ResearchState
from research_agent.synthesis_config import PASSAGE_MAX_CHARS
from research_agent.year_scope import stated_years, target_years

_GAP_TYPES = ("uncovered", "missing_organization", "unanswered_part", "forecast_only")
_GOOD_TIERS = ("authoritative", "reputable")
_CITATION_MARK = re.compile(r"\s*\[\s*E\s*\d+[^\]]*\]|[\r\n]+")  # in page text these are not ours
_WORD = re.compile(rf"[\w{DEVANAGARI}]+")
_CONFIDENCE_ORDER: tuple[Confidence, ...] = ("low", "medium", "high")


def build_statement_plan(state: ResearchState) -> StatementPlan:
    """Label every claim of the final report, and list its conflicts and gaps."""
    report = state.get("verification_report")
    if not isinstance(report, VerificationReport):
        raise ValueError("ResearchState 'verification_report' is missing; cannot plan statements.")
    items = {item.id: item for item in state.get("evidence_store") or []}
    raw_query = state.get("raw_query", "") or ""
    # Code compares figures itself, so the verifier's own comparisons are not repeated.
    compared = [c for c in report.claims if is_comparison(c.claim) and not gives_reason(c, raw_query)]
    report = report.model_copy(update={"claims": [c for c in report.claims if c not in compared]})
    sub_queries = state.get("sub_queries") or []
    years = target_years([raw_query, *(state.get("constraints") or []), *sub_queries])
    carried = [_original_claim(issue, state) for issue in state.get("carried_conflicts") or []]
    carried_keys = {_key(claim) for claim, _ in carried}

    statements: list[Statement] = []
    shown: list[Claim] = []  # the claims that are not withheld
    forecasts: list[tuple[Claim, Statement]] = []
    for sub_query in dict.fromkeys([*sub_queries, *(claim.sub_query for claim in report.claims)]):
        key = normalize_sub_query(sub_query)
        disputes = [claim for claim, _ in carried if normalize_sub_query(claim.sub_query) == key]
        disputed_text = _disputed_text(
            [c for c in report.claims if c.status == "contradicted" and normalize_sub_query(c.sub_query) == key], items
        )
        found = []
        for claim in report.claims:
            if normalize_sub_query(claim.sub_query) == key and _key(claim) not in carried_keys:
                found.append(_statement(claim, items, years, disputes, disputed_text))
                shown += [claim] if found[-1].label != "withheld" else []
                forecasts += [(claim, found[-1])] if found[-1].is_forecast and found[-1].label != "conflict" else []
        for claim, sides_known in carried:
            if normalize_sub_query(claim.sub_query) == key:
                statement = _statement(claim, items, years)
                if not sides_known:
                    both = list(claim.supporting_ids)
                    statement = statement.model_copy(update={
                        "reasons": [*statement.reasons, "sides_unknown"],
                        "sources": _source_names(both, items),
                        "evidence_ids": both,
                        "passages": {eid: _passage(claim.claim, items[eid]) for eid in both},
                    })
                found.append(statement)
                shown += [claim] if statement.label != "withheld" else []
        if found and all(statement.label == "withheld" for statement in found):
            found.append(_gap(sub_query, sub_query, "all_withheld"))
        statements.extend(found)

    repeated = [s for claim, s in forecasts if any(_repeats_actual(claim, other) for other in shown)]
    statements = [s for s in statements if not any(s is other for other in repeated)]

    asked = question_sides(raw_query)
    statements.extend(_comparisons(asked, compared, statements, items, raw_query))

    gaps = dict.fromkeys(
        (issue.type, issue.target, issue.sub_query)
        for issue in state.get("unresolved_issues") or [] if issue.type in _GAP_TYPES
    )
    statements = _with_forecast_notes(statements, items)
    present = _present_organizations(report.claims)
    missing = missing_measures(shown, raw_query)
    with_figure = _present_organizations(_figure_claims(shown, query_requirements(raw_query)))
    gapped = {target for kind, target, _ in gaps if kind == "missing_organization"}
    for kind, target, sub_query in gaps:
        if kind == "uncovered" and asked and asks_same_comparison(sub_query, raw_query, asked):
            continue  # the comparison, or the reason why there is none, already answers this part
        if kind == "missing_organization" and target in missing and target in with_figure:
            continue  # said below, with the figure that is missing
        if kind == "missing_organization" and present & _members(target):
            kind = "missing_figure"  # the organization is cited, but not for the figure asked about
        statements.append(_gap(target, sub_query, kind))
    statements.extend(
        _gap(organization, raw_query, code)
        for organization, codes in missing.items() if organization in with_figure or organization in present - gapped
        for code in codes
    )
    if not statements:
        statements.append(_gap(raw_query, raw_query, "nothing_researched"))
    return StatementPlan(
        statements=[s.model_copy(update={"id": f"S{n}"}) for n, s in enumerate(statements, start=1)],
        questions=[raw_query, *sub_queries],
        caveats=_caveats(statements, items, state.get("stop_reason")),
    )


def decide_confidence(plan: StatementPlan, reliability: str) -> Confidence:
    """Return the report's reliability, lowered by what the plan itself shows.

    "high" needs a fact and no conflict, gap or withheld claim. Without any fact or
    attributed statement the confidence is "low".
    """
    labels = {statement.label for statement in plan.statements}
    if not labels & {"fact", "attributed"}:
        cap: Confidence = "low"
    elif "fact" not in labels or labels & {"conflict", "withheld", "not_found"}:
        cap = "medium"
    else:
        cap = "high"
    rating: Confidence = "low" if reliability == "unverified" else reliability  # type: ignore[assignment]
    return min(cap, rating, key=_CONFIDENCE_ORDER.index)


def _comparisons(
    asked: Sequence[str],
    compared: Sequence[Claim],
    statements: Sequence[Statement],
    items: dict[str, EvidenceItem],
    question: str,
) -> list[Statement]:
    """Return the comparison the question asks for, and those the verifier made, redone in code.

    One that the user did not ask for and that fails is only counted among the claims left out.
    """
    found = [compare(asked, statements, items, question)] if asked else []
    done = {frozenset(asked)}
    for claim in compared:
        sides = claim_sides(claim.claim)
        if sides and frozenset(sides) in done:
            continue
        done.add(frozenset(sides or ()))
        result = compare(sides, statements, items, question) if sides else None
        if result is None or result.label != "comparison":
            result = Statement(
                id="", label="withheld", text=_clean(claim.claim), sub_query=claim.sub_query, reasons=["comparison_unchecked"]
            )
        found.append(result)
        same_part = [s for s in [*statements, *found] if s.sub_query == claim.sub_query]
        if all(s.label == "withheld" for s in same_part) and result in same_part:
            found.append(_gap(claim.sub_query, claim.sub_query, "all_withheld"))
    return found


def _repeats_actual(forecast: Claim, actual: Claim) -> bool:
    """Return True when an actual claim gives the same organization, metric, year and figures."""
    figures, others = figures_in(forecast.claim), figures_in(actual.claim)
    organizations = set(attributed_organizations(forecast.claim))
    return (
        actual.data_basis == "actual"
        and bool(organizations) and organizations == set(attributed_organizations(actual.claim))
        and metrics_in(forecast.claim) == metrics_in(actual.claim)
        and claim_years(forecast) == claim_years(actual)
        and kinds_given(forecast.claim) <= kinds_given(actual.claim)
        and bool(figures) and all(any(same_figure(figure, other) for other in others) for figure in figures)
    )


def _key(claim: Claim) -> tuple[str, str]:
    return normalize_sub_query(claim.sub_query), normalize_sub_query(claim.claim)


def _original_claim(issue: UnresolvedIssue, state: ResearchState) -> tuple[Claim, bool]:
    """Find the claim behind a carried conflict, because the issue itself mixes both sides' IDs."""
    wanted = normalize_sub_query(issue.sub_query), normalize_sub_query(issue.target)
    reports = state.get("reports_by_round") or {}
    for number in sorted(reports, reverse=True):
        for claim in reports[number].claims:
            if claim.status == "contradicted" and _key(claim) == wanted:
                return claim, True
    return Claim(
        claim=issue.target, sub_query=issue.sub_query, supporting_ids=issue.evidence_ids,
        status="contradicted", note="",
    ), False


def _members(target: str) -> set[str]:
    """Return the organizations a missing_organization issue is about: one, or a whole category."""
    category = ORGANIZATION_CATEGORIES.get(target)
    return set(category.members) if category else {target}


def _gap(text: str, sub_query: str, reason: str) -> Statement:
    return Statement(id="", label="not_found", text=text, sub_query=sub_query, reasons=[reason])


def _statement(
    claim: Claim,
    items: dict[str, EvidenceItem],
    years: set[int],
    disputes: Sequence[Claim] = (),
    disputed_text: str = "",
) -> Statement:
    """Label one claim.

    ``disputes`` are the carried conflicts of its sub-query, and ``disputed_text`` holds the
    figures that the report itself lists as contradicted there.
    """
    unknown = {*claim.supporting_ids, *claim.contradicting_ids} - items.keys()
    if unknown:
        raise ValueError(f"Claim cites evidence IDs that are not in the store: {sorted(unknown)}")

    withheld: list[str] = []
    all_text = "\n".join(_text(items[eid]) for eid in claim.supporting_ids)
    if missing_figures(claim.claim, all_text):
        withheld.append("figure_not_in_source")
    if "misattributed" in claim.organization_support.values():
        withheld.append("misattributed")

    used_ids, corroborating = _usable_evidence(claim, items)
    named = attributed_organizations(claim.claim)
    used_ids.sort(key=lambda eid: not any(is_own_site(name, items[eid].domain) for name in named or ORGANIZATION_DOMAINS))
    opposing = list(claim.contradicting_ids)
    disputed = False
    for dispute in disputes:
        dispute_ids = [*dispute.supporting_ids, *dispute.contradicting_ids]
        others = [eid for eid in dispute_ids if eid not in used_ids]
        if others and len(others) < len(dispute_ids):  # the claim rests on one side of the dispute
            opposing.extend(eid for eid in others if eid not in opposing)
        else:
            disputed = True
    conflict = ["contradicted"] if claim.status == "contradicted" or opposing else []

    text, metric_note = _clean(claim.claim), None
    if figures_in(text) and not conflict and not withheld:
        sentences = {eid: figure_sentence(text, items[eid]) for eid in used_ids}
        kind = kind_in_sources(text, list(sentences.values()))
        if kind == "battery":  # keep that wording, and cite only the pages that have it
            used_ids = [eid for eid in used_ids if electric_kind(sentences[eid]) == "battery"]
            corroborating = [item for item in corroborating if item.id in used_ids]
            text = with_source_wording(text, [sentences[eid] for eid in used_ids])
        elif kind == "plug_in" and electric_kind(text) == "battery":
            withheld.append("figure_not_in_source")
        elif kind:
            metric_note = "metric_unclear" if kind == "unclear" else "includes_plug_ins"
    origins, origins_known = count_figure_origins(claim.claim, corroborating)

    hedges = _hedge_reasons(claim.model_copy(update={"supporting_ids": used_ids}), items, years)
    if disputed:
        hedges.append("disputed_sub_query")
    if claim.status != "contradicted" and _shares_figure(claim.claim, disputed_text):
        hedges.append("disputed_figure")

    is_forecast = claim.data_basis == "forecast"
    if withheld:
        label = "withheld"
    elif conflict:
        label = "conflict"
    elif hedges:
        label = "hedged"
    elif claim.status == "consistent" and origins >= 2 and not is_forecast:
        label = "fact"
    else:
        label = "attributed"
        if len({item.domain for item in corroborating}) > origins:
            hedges.append("same_origin" if origins_known else "independence_unknown")  # explains why several sites do not make a fact
    passages = {eid: _passage(claim.claim, items[eid]) for eid in [*used_ids, *opposing]}
    for eid in used_ids:
        quoted = [_clean(quote.text) for quote in claim.quotes if quote.evidence_id == eid]
        if quoted:
            passages[eid] = " ... ".join(quoted)
    if opposing and measures_differ(
        claim.claim, "\n".join(passages[eid] for eid in used_ids), "\n".join(passages[eid] for eid in opposing)
    ):
        conflict.append("different_metrics")
    # Only a page that states the cause may be named for a reason; the others stay cited.
    speakers = [eid for eid in used_ids if eid in cause_ids(claim)] or used_ids
    return Statement(
        id="", label=label, text=text, sub_query=claim.sub_query,
        reasons=[*withheld, *conflict, *hedges], is_forecast=is_forecast,
        sources=_source_names(speakers, items), opposing_sources=_source_names(opposing, items),
        uncredited=[org for org, support in claim.organization_support.items() if support == "misattributed"],
        evidence_ids=used_ids, contradicting_ids=opposing,
        passages=passages, metric_note=metric_note,
    )


def _with_forecast_notes(statements: list[Statement], items: dict[str, EvidenceItem]) -> list[Statement]:
    """Mark forecasts that differ from another one by the same publisher; both stay in the answer."""
    usable = [s for s in statements if s.label != "withheld"]
    result: list[Statement] = []
    for statement in statements:
        notes = {
            _forecast_note(statement, other, items) for other in usable
            if statement in usable and other is not statement and forecasts_differ(statement, other)
        }
        if notes:  # with several others, "older" or "newer" must hold for all of them
            note = notes.pop() if len(notes) == 1 else "publisher_differs"
            statement = statement.model_copy(update={"reasons": [*statement.reasons, note]})
        result.append(statement)
    return result


def _forecast_note(statement: Statement, other: Statement, items: dict[str, EvidenceItem]) -> str:
    """Say whether the other forecast is older or newer, if every cited page has a known date."""
    mine, theirs = ([publication_date(items[eid]) for eid in s.evidence_ids] for s in (statement, other))
    if all([*mine, *theirs]):
        if max(theirs) < min(mine):
            return "publisher_older_differs"
        if max(mine) < min(theirs):
            return "publisher_newer_differs"
    return "publisher_differs"


def _disputed_text(contradicted: Sequence[Claim], items: dict[str, EvidenceItem]) -> str:
    """Return the contradicted claims with the opposing passages."""
    return "\n".join(
        text for claim in contradicted
        for text in [claim.claim, *(_passage(claim.claim, items[eid]) for eid in claim.contradicting_ids if eid in items)]
    )


def _shares_figure(claim: str, text: str) -> bool:
    return any(same_figure(mine, other) for mine in figures_in(claim) for other in figures_in(text))


def _text(item: EvidenceItem) -> str:
    return f"{item.title}\n{item.content}"


def _tier(item: EvidenceItem) -> SourceTier:
    return source_tier(item.url, item.title, item.content)


def _usable_evidence(claim: Claim, items: dict[str, EvidenceItem]) -> tuple[list[str], list[EvidenceItem]]:
    """Return the IDs to cite, and the sources that each back the whole claim.

    A source without the claim's figures is not cited when another source has them, and a
    low-tier source is not cited beside a better one. A reason keeps every quoted source,
    because each may be the only support for its part.
    """
    ids = list(claim.supporting_ids)
    complete = [eid for eid in ids if not missing_figures(claim.claim, _text(items[eid]))]
    ids = complete or ids
    better = [eid for eid in ids if _tier(items[eid]) != "low"]
    return (ids if claim.quotes else better or ids), [items[eid] for eid in better if eid in complete]


def _hedge_reasons(claim: Claim, items: dict[str, EvidenceItem], years: set[int]) -> list[str]:
    """Return why the claim's own support is too weak to repeat it plainly."""
    cited = [items[eid] for eid in claim.supporting_ids]
    reasons: list[str] = []
    enough = all if claim.quotes else any  # every quoted source carries a part of the reason
    if not enough(_tier(item) in _GOOD_TIERS for item in cited):
        reasons.append("weak_sources")
    if "secondhand" in claim.organization_support.values() or _unsupported_organizations(claim, items):
        reasons.append("secondhand")
    if any(quote_period(quote, items[quote.evidence_id], years) == "unknown" for quote in claim.quotes):
        reasons.append("period_unknown")
    elif stated_years(claim.claim) - set().union(*(stated_years(item.content) for item in cited)):
        reasons.append("year_not_in_source")
    if claim.answer_type != "figure":
        # Stage 7 resets an explanation of the wrong period to "unknown", so check those again.
        explanation = claim.model_copy(update={"answer_type": "explanation"})
        if _check_explanation_periods([explanation], items, {}, years)[1]:
            reasons.append("wrong_period")
    if _NO_CONTRADICTING_NOTE in claim.note:
        reasons.append("possible_conflict")
    return reasons


def _source_names(ids: Sequence[str], items: dict[str, EvidenceItem]) -> list[str]:
    """Return the configured organization that owns each page, else the page's domain."""
    return list(dict.fromkeys(
        next((org for org in ORGANIZATION_DOMAINS if organization_owns_domain(org, items[eid].domain)), items[eid].domain)
        for eid in ids
    ))


def _clean(text: str) -> str:
    """Remove text that would look like one of the answer's own citations, and line breaks."""
    return _CITATION_MARK.sub(" ", text).strip()


def _words(text: str) -> set[str]:
    return set(_WORD.findall(fold(text).casefold()))


def _passage(claim: str, item: EvidenceItem) -> str:
    """Return the sentence closest to the claim, by its figures and then its words.

    Further sentences are added, while they fit, for figures the first one does not give.
    """
    figures, words = figures_in(claim), _words(claim)

    def matching(sentence: str) -> list[int]:
        return [f.start for f in figures_in(sentence) if any(same_figure(f, wanted) for wanted in figures)]

    sentences = sorted(
        (_clean(s) for s in split_sentences(item.content)),
        key=lambda s: (len(matching(s)), len(words & _words(s))), reverse=True,
    )
    sentence = sentences[0] or _clean(item.title)
    if len(sentence) <= PASSAGE_MAX_CHARS:
        for other in sentences[1:]:
            longer = f"{sentence} ... {other}"
            if len(longer) <= PASSAGE_MAX_CHARS and (
                len(missing_figures(claim, longer)) < len(missing_figures(claim, sentence))
            ):
                sentence = longer
        return sentence
    room = PASSAGE_MAX_CHARS - 2 * len("...")
    start = max(0, min(min(matching(sentence), default=0) - room // 2, len(sentence) - room))
    return f"{'...' if start else ''}{sentence[start:start + room]}{'...' if start + room < len(sentence) else ''}"


def _caveats(
    statements: Sequence[Statement],
    items: dict[str, EvidenceItem],
    stop_reason: Optional[str],
) -> list[Caveat]:
    caveats: list[Caveat] = []
    undated = dict.fromkeys(
        eid for statement in statements if statement.label != "withheld" and figures_in(statement.text)
        for eid in [*statement.evidence_ids, *statement.contradicting_ids]
        if not items[eid].published_date.strip()
    )
    if undated:
        caveats.append(Caveat(code="publication_date_unknown", evidence_ids=list(undated)))
    if stop_reason not in (None, "sufficient"):
        caveats.append(Caveat(code="stopped_early", detail=stop_reason))
    return caveats
