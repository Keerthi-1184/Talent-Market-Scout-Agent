"""Step 5 — structured brief. The LLM writes prose; CODE owns every number, confidence
tag, salary band and run note, so each figure traces back to real postings."""

from __future__ import annotations

from typing import Any

from langgraph.store.base import BaseStore

from talent_scout.analytics import Stats, build_facts, is_grounded, round_nice
from talent_scout.llm_utils import StructuredOutputError, structured_invoke
from talent_scout.prompts import BRIEF_SYSTEM
from talent_scout.schemas import (
    BriefDraft,
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
)
from talent_scout.state import AgentState

PREF_NAMESPACE = lambda user_id: ("prefs", user_id)  # noqa: E731
DIM_ORDER = {"demand": 0, "compensation": 1, "skills": 2, "employers": 3, "titles": 4}


def _heuristic_outlook(s: Stats) -> tuple[str, str]:
    """Rule-based fallback only. Demand-side signal; cannot see talent supply."""
    n = s.n_relevant
    if n >= 100:
        return "Hard to fill", f"High demand: {n} relevant postings suggest many employers competing for the same talent."
    if n >= 20:
        return "Competitive", f"Moderate demand: {n} relevant postings from {s.n_employers} employers."
    return "Favourable", f"Light demand: {n} relevant postings (low volume can also mean a niche role)."


def _band(s: Stats) -> str:
    """A band needs enough disclosed pay AND a real spread; otherwise be honest about it."""
    if s.n_salary >= 10 and s.salary_p25 and s.salary_p75 and round_nice(s.salary_p25) < round_nice(s.salary_p75):
        return (
            f"{s.salary_currency} {round_nice(s.salary_p25):,} to {round_nice(s.salary_p75):,} per year "
            f"(middle 50% of {s.n_salary} postings that disclose pay)"
        )
    if s.n_salary >= 3 and s.salary_median:
        return (
            f"Indicative only: median {s.salary_currency} {s.salary_median:,} per year from "
            f"{s.n_salary} postings (too few disclosed salaries for a reliable band)"
        )
    return "Insufficient salary data"


def write_brief(state: AgentState, *, store: BaseStore) -> dict[str, Any]:
    stats = Stats.model_validate(state.get("merged_analysis") or {})
    retries = int(state.get("fetch_retries") or 0)
    plan = state.get("search_plan") or {}
    min_relevant = int(plan.get("min_relevant", 30))
    warnings: list[str] = list(state.get("data_warnings") or [])

    notes = RunNotes(
        questions_asked=list(state.get("asked_questions") or []),
        answers_given=state.get("clarifying_answers") or "",
        postings_fetched=stats.n_fetched,
        postings_analysed=stats.n_relevant,
        fetch_retries_used=retries,
        queries_run=list(state.get("queries_run") or []),
        assumptions=list(dict.fromkeys((state.get("assumptions") or []) + stats.notes)),
    )

    role = state.get("role") or stats.role
    location = state.get("location") or stats.location

    # ---- no usable data: honest empty brief, never garbage ----
    if stats.n_relevant == 0:
        api_down = bool(state.get("last_fetch_error")) and not state.get("postings")
        why = (
            "The jobs API could not be reached; see warnings."
            if api_down
            else "No relevant postings were found even after broadening the search."
        )
        notes.data_warnings = list(dict.fromkeys(warnings))
        brief = MarketBrief(
            role=role,
            location=location,
            summary=f"No relevant postings for {role} in {location} could be analysed.",
            insights=[],
            recommendations=Recommendations(
                suggested_job_title=role, salary_band="Insufficient salary data", top_skills_for_jd=[]
            ),
            hiring_outlook=HiringOutlook(
                label="Hard to fill",
                reason="Provisional: no postings were found, which may mean a niche role or a search/API gap rather than real scarcity.",
            ),
            low_data_warning=why,
            run_notes=notes,
        )
        return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief, stats)}

    # ---- facts are computed in code; the LLM may only talk about them ----
    facts = build_facts(stats, retries)
    by_id = {f.id: f for f in facts}
    fact_texts = [f.text for f in facts]
    context = (
        f"Role: {stats.role}\nLocation: {stats.location}\n"
        f"Search broadened {retries} time(s). "
        f"{'Fewer relevant postings than targeted; data is thin.' if stats.n_relevant < min_relevant else ''}\n"
        f"Assumptions: {notes.assumptions}\n\nFACTS:\n"
        + "\n".join(f"{f.id} [{f.dimension}] (evidence: {f.evidence_count} postings) {f.text}" for f in facts)
    )
    draft: BriefDraft | None = None
    try:
        draft = structured_invoke(BriefDraft, system=BRIEF_SYSTEM, user=context)
    except StructuredOutputError as exc:
        warnings.append(f"write_brief: LLM failed ({exc}); deterministic brief used")

    def make_insight(fact, text: str) -> Insight:
        return Insight(
            finding=text,
            confidence=fact.confidence,  # computed from thresholds, never from the LLM
            n_postings=fact.evidence_count,
            why_this_confidence=f"{fact.evidence_count} supporting postings (thresholds in README).",
            dimension=fact.dimension,
            fact_id=fact.id,
        )

    insights: list[Insight] = []
    used: set[str] = set()
    for d in draft.insights if draft else []:
        fact = by_id.get(d.fact_id)
        if fact is None or fact.id in used:
            continue
        used.add(fact.id)
        text = d.finding.strip()
        if not is_grounded(text, [fact.text]):
            warnings.append(f"Insight {fact.id}: LLM text contained a number not in the data; replaced with the computed fact.")
            text = fact.text
        insights.append(make_insight(fact, text))
    for fact in facts:  # guarantee demand / compensation / skills are always covered
        if fact.id not in used and fact.dimension in {"demand", "compensation", "skills"}:
            insights.append(make_insight(fact, fact.text))
    insights.sort(key=lambda i: (DIM_ORDER.get(i.dimension, 9), i.fact_id))

    # ---- summary & outlook (grounded or replaced) ----
    summary = draft.summary.strip() if draft else ""
    if not summary or not is_grounded(summary, fact_texts):
        if draft:
            warnings.append("Summary contained a number not in the data; replaced with a computed summary.")
        summary = (
            f"{stats.n_relevant} relevant {stats.role} postings from {stats.n_employers} employers "
            f"were analysed in {stats.location}."
        )
        if stats.n_salary:
            summary += (
                f" {stats.n_salary} postings disclose pay, with a median of "
                f"{stats.salary_currency} {stats.salary_median:,} per year."
            )
    if retries:
        summary += f" The search was broadened {retries} time(s) to find enough postings."

    if draft:
        label = draft.outlook
        reason = " ".join(draft.outlook_reason.split())
        if not is_grounded(reason, fact_texts):
            _, reason = _heuristic_outlook(stats)
            warnings.append("Outlook reason contained a number not in the data; replaced with a rule-based reason.")
    else:
        label, reason = _heuristic_outlook(stats)

    if stats.n_relevant < min_relevant:
        reason = f"Provisional (thin data): {reason}"

    # ---- recommendations: skills must exist in the data; the band is computed ----
    known = {x["skill"].lower(): x["skill"] for x in stats.top_skills}
    skills = [known[k.lower()] for k in (draft.top_skills_for_jd if draft else []) if k.lower() in known]
    for x in stats.top_skills:
        if len(skills) >= 5:
            break
        if x["skill"] not in skills:
            skills.append(x["skill"])
    title = (draft.suggested_job_title.strip() if draft and draft.suggested_job_title.strip()
             else (stats.top_titles[0]["title"] if stats.top_titles else stats.role))
    advice = draft.jd_advice.strip() if draft else ""
    if advice and not is_grounded(advice, fact_texts):
        advice = ""

    low = None
    if stats.n_relevant < min_relevant:
        low = (
            f"Only {stats.n_relevant} relevant postings were found (target {min_relevant}) after "
            f"{retries} broadening attempt(s). Treat findings as directional."
        )

    notes.data_warnings = list(dict.fromkeys(warnings))
    brief = MarketBrief(
        role=role,
        location=location,
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            suggested_job_title=title, salary_band=_band(stats), top_skills_for_jd=skills, jd_advice=advice
        ),
        hiring_outlook=HiringOutlook(label=label, reason=reason),
        low_data_warning=low,
        run_notes=notes,
    )

    # Long-term memory: remember ONLY a currency the user actually stated.
    # NOTE: `store` must be annotated plainly as BaseStore (not `BaseStore | None`);
    # with `from __future__ import annotations` LangGraph skips injecting Optional-typed stores.
    if store is not None and state.get("currency_explicit") and state.get("currency"):
        store.put(PREF_NAMESPACE(state.get("user_id") or "default"), "preferences",
                  {"currency": state["currency"]})

    return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief, stats)}


def render_markdown(brief: MarketBrief, stats: Stats | None = None) -> str:
    lines: list[str] = [f"# Talent market brief — {brief.role}, {brief.location}", ""]
    if brief.low_data_warning:
        lines += [f"> **Data warning:** {brief.low_data_warning}", ""]
    lines += ["## Summary", brief.summary, "", "## Insights"]
    for i in brief.insights:
        lines.append(
            f"- **[{i.confidence}]** {i.finding} _({i.n_postings} postings; {i.why_this_confidence})_"
        )
    if not brief.insights:
        lines.append("- No insights available.")
    rec = brief.recommendations
    lines += ["", "## Recommendations", f"- **Job title:** {rec.suggested_job_title}",
              f"- **Salary band:** {rec.salary_band}"]
    if rec.top_skills_for_jd:
        lines.append(f"- **Lead the JD with:** {', '.join(rec.top_skills_for_jd)}")
    if rec.jd_advice:
        lines.append(f"- **Advice:** {rec.jd_advice}")
    lines += ["", "## Hiring outlook", f"**{brief.hiring_outlook.label}** — {brief.hiring_outlook.reason}", ""]

    if stats and stats.n_relevant:
        lines += ["## Evidence snapshot",
                  f"- Postings analysed: **{stats.n_relevant}** (of {stats.n_fetched} fetched, deduplicated)",
                  f"- Unique employers: **{stats.n_employers}**"]
        if stats.median_age_days is not None:
            lines.append(f"- Recency: median age {stats.median_age_days} days; {stats.pct_last_14d}% posted in the last 14 days")
        if stats.n_salary:
            lines.append(
                f"- Pay ({stats.salary_currency} / year, n={stats.n_salary}, {stats.salary_disclosure_pct}% disclose): "
                f"P25 {stats.salary_p25:,} · median {stats.salary_median:,} · P75 {stats.salary_p75:,}"
            )
        else:
            lines.append("- Pay: no employer-stated salaries found")
        if stats.top_employers:
            lines.append("- Top employers: " + ", ".join(f"{e['name']} ({e['count']})" for e in stats.top_employers))
        lines.append("")

    n = brief.run_notes
    lines.append("## Run notes")
    if n.questions_asked:
        lines.append("**Questions asked**")
        lines += [f"- {q}" for q in n.questions_asked]
        lines.append(f"**Answers:** {n.answers_given or '—'}")
    else:
        lines.append("- No clarifying questions (request was clear).")
    lines += [f"- Postings fetched (deduplicated): {n.postings_fetched}; analysed: {n.postings_analysed}",
              f"- Broaden retries used: {n.fetch_retries_used} of 2; API queries run: {len(n.queries_run)}"]
    if n.assumptions:
        lines.append("**Assumptions**")
        lines += [f"- {a}" for a in n.assumptions]
    if n.data_warnings:
        lines.append("**Warnings**")
        lines += [f"- {w}" for w in n.data_warnings]
    lines.append("")
    return "\n".join(lines)