"""Turn a statement plan into text without an LLM, and add citations and notes to any draft.

All user-visible wording is in WORDING, one entry per language.
"""

import re
from typing import Any, Iterable

from research_agent.answer_models import AnswerDraft, AnswerSentence, Statement, StatementPlan
from research_agent.data_basis import figure_year
from research_agent.figures import figures_in
from research_agent.organization_config import organizations_named_in, text_names_organization, text_names_source
from research_agent.query_requirements import query_requirements
from research_agent.year_scope import target_years

# TODO(hi/mr): add Hindi and Marathi words when that wording is added.
_ASKS_ABOUT_DIFFERENCE = re.compile(r"differ|discrepan|disagree|diverg|\bvar(?:y|ies)\b", re.IGNORECASE)

WORDING: dict[str, dict[str, Any]] = {
    "en": {
        "end": ".",
        "and": " and ",
        "according_to": "According to {sources}: {text}",
        "conflict": "Sources disagree. {sources}: \u201c{text}\u201d. {opposing}",
        "opposing_side": "{source}: \u201c{passage}\u201d",
        "conflict_unknown_sides": "Sources disagree ({sources}): {text}",
        "forecast": "forecast",
        "higher": "Based on these figures, {names[0]} ({figures[0]}) was higher than {names[1]} ({figures[1]}) in {year}{scope}",
        "equal": "Based on these figures, {names[0]} and {names[1]} had the same figure ({figures[0]}) in {year}{scope}",
        "battery_only": ", counting only battery-electric vehicles",
        "from_model": "From model knowledge, not checked against sources:\n{text}",
        "notes": {
            "weak_sources": "source quality not established",
            "secondhand": "reported second-hand",
            "year_not_in_source": "we could not confirm the year in the source",
            "wrong_period": "the source discusses a different period",
            "period_unknown": "we could not confirm this applies to {years}",
            "possible_conflict": "another source may disagree",
            "disputed_sub_query": "other sources disagree on this topic",
            "disputed_figure": "this figure is disputed",
            "same_origin": "these sites repeat one original report",
            "independence_unknown": "we could not confirm that these sites are independent",
            "metric_unclear": "we could not confirm whether plug-in hybrids are included",
            "includes_plug_ins": "includes plug-in hybrids",
            "different_metrics": "the sources may measure different things",
            "publisher_differs": "the same publisher also gives a different forecast",
            "publisher_older_differs": "an older forecast by the same publisher differs",
            "publisher_newer_differs": "a newer forecast by the same publisher differs",
            "sides_unknown": "which source says what could not be determined",
        },
        # {part} is one of the two "part" texts, and {name} an organization with its article.
        "gaps": {
            "uncovered": "We could not answer {part}.",
            "missing_organization": "We could not confirm anything from {name}.",
            "missing_figure": "We could not confirm {owner} actual full-year figure{for_year}.",
            "missing_total": "We could not confirm {owner} {actual}total{for_year}.",
            "missing_global_total": "We could not confirm {owner} {actual}global total{for_year}.",
            "missing_growth": "We could not confirm {owner} {actual}growth figure{for_year}.",
            "missing_share": "We could not confirm {owner} {actual}share figure{for_year}.",
            "unanswered_part": "We could not confirm an explanation {reason}.",
            "forecast_only": "We could not confirm an actual figure for {text}.",
            "all_withheld": "We could not confirm an answer to {part}.",
            "compare_missing": "We could not compare {sides} because we could not confirm a figure for {missing}.",
            "compare_unmatched": "We could not compare {sides} because it is not clear which figures belong together.",
            "compare_unit": "We could not compare {sides} because the figures have different units.",
            "compare_metric": "We could not compare {sides} because the sources measure different things.",
            "compare_unclear": "We could not compare {sides} because it is not clear whether both figures include plug-in hybrids.",
            "compare_year": "We could not compare {sides} because the figures are not clearly for the same year.",
            "compare_conflict": "We could not compare {sides} because the sources give conflicting figures.",
            "nothing_researched": "We could not complete any research for this question.",
            "not_answered": "We could not confirm an answer to this question.",
        },
        "asked_period": "the period asked about",
        "part": "the part about {names}",
        "part_unnamed": "one part of the question",
        "actual": "actual ",
        "for_year": " for {year}",
        "reason_difference": "for the difference",
        "reason_other": "of the reasons",
        "with_article": ("IEA", "IMF", "OECD", "RBI", "NPCI", "ICCT", "EAFO", "US EIA", "World Bank"),
        # One claim, then several.
        "withheld": {
            "comparison_unchecked": (
                "We left out a comparison because we could not check it against two matching figures.",
                "We left out {n} comparisons because we could not check them against two matching figures.",
            ),
            "not_on_page": (
                "We left out a claim because we could not confirm it on its cited page.",
                "We left out {n} claims because we could not confirm them on their cited pages.",
            ),
            "figure_not_in_source": (
                "We left out a claim because we could not confirm its figure in the cited source.",
                "We left out {n} claims because we could not confirm their figures in the cited sources.",
            ),
            "misattributed": (
                "We left out a claim about {names} because we could not confirm that it comes from {names}.",
                "We left out {n} claims about {names} because we could not confirm that they come from {names}.",
            ),
        },
        "misattributed_unnamed": (
            "We left out a claim because we could not confirm that it comes from the organization it names.",
            "We left out {n} claims because we could not confirm that they come from the organizations they name.",
        ),
        "withheld_conflict": "Sources also disagree on this.",
        "stopped": {
            "empty_plan": "The question could not be split into parts to research, so nothing was searched.",
            "unverified_after_retry": "Some points are still open because the sources could not be checked reliably.",
            "no_new_evidence": "Some points are still open because a further search found nothing new.",
            "no_progress": "Some points are still open because a further search did not help.",
            "budget_exhausted": "Some points are still open because we reached the search limit.",
            "time_budget_exhausted": "Some points are still open because we ran out of time.",
            "no_new_queries": "Some points are still open because there was nothing new to search for.",
            "planner_failed": "Some points are still open because planning a further search failed.",
            "search_failed": "Some points are still open because a further search failed.",
            "reverification_failed": "Some points are still open because checking the new sources failed.",
        },
        "caveats": {
            "publication_date_unknown": (
                "We could not tell when this source was published: {ids}.",
                "We could not tell when these sources were published: {ids}.",
            ),
            "stopped_early": "{reason}",
            "llm_unavailable": "No language model was available to read the sources.",
            "low_tier_only": "We found only low-quality sources for this question.",
            "llm_not_used": "This answer was put together from the checked claims without a language model.",
        },
    },
}


def _wording(language: str) -> dict[str, Any]:
    if language not in WORDING:
        raise ValueError(f"No answer wording for language {language!r}; available: {sorted(WORDING)}")
    return WORDING[language]


def direct_text(answer: str, language: str) -> str:
    """Put the fixed label in front of an answer that comes from model knowledge."""
    return _wording(language)["from_model"].format(text=answer.strip())


def usable_statements(plan: StatementPlan) -> list[Statement]:
    """Return the statements a draft must word; gaps and withheld claims are left to code."""
    return [s for s in plan.statements if s.label not in ("withheld", "not_found")]


def template_draft(plan: StatementPlan, language: str) -> AnswerDraft:
    """Word every statement from its own claim text and passages."""
    words = _wording(language)
    return AnswerDraft(sentences=[
        AnswerSentence(statement_id=s.id, text=_sentence(s, words)) for s in usable_statements(plan)
    ])


def comparison_texts(statement: Statement) -> list[str]:
    """Return the only wordings a comparison may have, one per language."""
    return [_sentence(statement, words) for words in WORDING.values()]


def _sentence(statement: Statement, words: dict[str, Any]) -> str:
    if statement.comparison:
        found = statement.comparison
        return words["equal" if found.is_equal else "higher"].format(
            names=found.names, figures=found.figures, year=found.year, scope=words["battery_only"] if found.battery_only else "",
        )
    text = _without_end(statement.text)
    sources = words["and"].join(statement.sources)
    if statement.label == "conflict":
        if not statement.contradicting_ids:
            return words["conflict_unknown_sides"].format(sources=sources, text=text)
        passages = dict.fromkeys(statement.passages[eid] for eid in statement.contradicting_ids)
        opposing = words["opposing_side"].format(
            source=words["and"].join(statement.opposing_sources), passage=" / ".join(passages)
        )
        return words["conflict"].format(sources=sources, text=text, opposing=opposing)
    if statement.label == "fact" or any(text_names_source(text, source) for source in statement.sources):
        return text
    return words["according_to"].format(sources=sources, text=text)


def _without_end(text: str) -> str:
    return text.strip().rstrip(".\u0964").rstrip()


def cited_ids(statement: Statement) -> list[str]:
    """Return the evidence IDs shown after a statement."""
    return list(dict.fromkeys([*statement.evidence_ids, *statement.contradicting_ids]))


def render_answer(plan: StatementPlan, draft: AnswerDraft, language: str) -> str:
    """Return one line per statement: its wording, citations and notes. Gaps come last."""
    words = _wording(language)
    texts = {sentence.statement_id: sentence.text for sentence in draft.sentences}
    years = words["and"].join(map(str, sorted(target_years(plan.questions)))) or words["asked_period"]
    lines = []
    for statement in usable_statements(plan):
        citations = "".join(f"[{eid}]" for eid in cited_ids(statement))
        notes = [words["forecast"]] if statement.is_forecast else []
        reasons = [r for r in [*statement.reasons, statement.metric_note] if r in words["notes"]]
        notes += [words["notes"][reason].format(years=years) for reason in reasons]
        note = f" ({'; '.join(notes)})" if notes else ""
        lines.append(f"{_without_end(texts[statement.id])} {citations}{note}{words['end']}")
    return "\n".join([*lines, *gap_lines(plan, language)])


def gap_lines(plan: StatementPlan, language: str) -> list[str]:
    """Return the line for every gap. Code writes these, so they carry no citation."""
    words = _wording(language)
    lines = []
    for statement in plan.statements:
        if statement.label == "not_found" and not _only_the_explanation_is_missing(statement, plan):
            names = _asked_names(organizations_named_in(statement.sub_query), plan, words)
            year = figure_year(_question(plan))
            name = _with_article(statement.text, words)
            lines.append(words["gaps"][statement.reasons[0]].format(
                sides=words["and"].join(statement.compared), missing=words["and"].join(statement.missing_sides),
                text=statement.text, name=name, owner=f"{name}'" if name.endswith("s") else f"{name}'s",
                actual="" if query_requirements(_question(plan)).asks_forecast else words["actual"],
                part=words["part"].format(names=names) if names else words["part_unnamed"],
                for_year=words["for_year"].format(year=year) if year else "",
                reason=words["reason_difference" if _ASKS_ABOUT_DIFFERENCE.search(_question(plan)) else "reason_other"],
            ))
    return list(dict.fromkeys(lines))


def _only_the_explanation_is_missing(gap: Statement, plan: StatementPlan) -> bool:
    """Say whether a gap only repeats the plan's line about the missing explanation.

    That is so for an open sub-query about a difference when every organization it compares has
    an actual figure in the answer.
    """
    names = [n for n in organizations_named_in(gap.sub_query) if text_names_organization(_question(plan), n)]
    with_figure = [s.text for s in usable_statements(plan) if not s.is_forecast and figures_in(s.text)]
    return (
        gap.reasons == ["uncovered"]
        and any("unanswered_part" in s.reasons for s in plan.statements)
        and _ASKS_ABOUT_DIFFERENCE.search(gap.sub_query) is not None
        and bool(names)
        and all(any(text_names_organization(text, name) for text in with_figure) for name in names)
    )


def _question(plan: StatementPlan) -> str:
    return plan.questions[0] if plan.questions else ""


def _with_article(name: str, words: dict[str, Any]) -> str:
    return f"the {name}" if name in words["with_article"] else name


def _asked_names(names: Iterable[str], plan: StatementPlan, words: dict[str, Any]) -> str:
    """Join the names that the user's own question has. Others are hints the planner added."""
    asked = [name for name in names if text_names_organization(_question(plan), name)]
    return words["and"].join(_with_article(name, words) for name in asked)


def caveat_texts(plan: StatementPlan, language: str) -> list[str]:
    """Return the caveats. Withheld claims are counted by reason, never repeated."""
    words = _wording(language)
    withheld: dict[tuple[str, str], list[bool]] = {}  # (reason, names) -> whether each is also disputed
    for statement in plan.statements:
        if statement.label == "withheld":
            reason = next(r for r in statement.reasons if r in words["withheld"])
            names = _asked_names(statement.uncredited, plan, words) if reason == "misattributed" else ""
            withheld.setdefault((reason, names), []).append("contradicted" in statement.reasons)
    texts = []
    for (reason, names), disputed in withheld.items():
        forms = words["misattributed_unnamed"] if reason == "misattributed" and not names else words["withheld"][reason]
        text = forms[len(disputed) > 1].format(n=len(disputed), names=names)
        texts.append(f"{text} {words['withheld_conflict']}" if any(disputed) else text)
    for caveat in plan.caveats:
        form = words["caveats"][caveat.code]
        if caveat.code == "publication_date_unknown":
            form = form[len(caveat.evidence_ids) > 1]
        texts.append(form.format(
            ids=", ".join(caveat.evidence_ids),
            reason=words["stopped"][caveat.detail] if caveat.code == "stopped_early" else "",
        ))
    return list(dict.fromkeys(texts))
