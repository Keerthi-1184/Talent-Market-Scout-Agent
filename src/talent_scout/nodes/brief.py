"""Step 5 — structured brief (Pydantic) plus a readable Markdown rendering."""

from __future__ import annotations

import json
from typing import Any

from langgraph.store.base import BaseStore

from talent_scout.llm_utils import structured_invoke
from talent_scout.prompts import BRIEF_SYSTEM
from talent_scout.salary import format_money
from talent_scout.schemas import MarketBrief, MergedAnalysis, RunNotes
from talent_scout.state import AgentState

PREF_NAMESPACE = lambda user_id: ("prefs", user_id)  # noqa: E731


def write_brief(state: AgentState, *, store: BaseStore | None = None) -> dict[str, Any]:
    analysis_raw = state.get("merged_analysis") or {}
    if isinstance(analysis_raw, MergedAnalysis):
        analysis = analysis_raw
    else:
        analysis = MergedAnalysis.model_validate(analysis_raw)

    asked = list(state.get("asked_questions") or [])
    if not asked and state.get("clarifying_answers"):
        asked = list(state.get("clarifying_questions") or [])
    run_notes = RunNotes(
        questions_asked=asked,
        answers_given=state.get("clarifying_answers") or "",
        postings_analysed=analysis.demand.n_postings,
        fetch_retries_used=int(state.get("fetch_retries") or 0),
        assumptions=list(state.get("assumptions") or []),
        data_warnings=list(state.get("data_warnings") or []),
    )
    # If we asked questions, they may have been cleared after a successful clarify.
    # Recover from clarify_rounds instead.
    if state.get("clarifying_answers") and not run_notes.questions_asked:
        run_notes.questions_asked = [
            "(see answers — questions were consumed after resume)"
        ]

    user = (
        f"Role: {state.get('role')}\n"
        f"Location: {state.get('location')}\n"
        f"Seniority: {state.get('seniority') or 'unspecified'}\n"
        f"Work mode: {state.get('work_mode')}\n"
        f"Reporting currency: {state.get('currency')}\n\n"
        f"COMPUTED ANALYSIS (ground truth):\n"
        f"{json.dumps(analysis.model_dump(), indent=2)}\n\n"
        f"RUN NOTES TO INCLUDE:\n"
        f"{run_notes.model_dump_json(indent=2)}\n"
    )
    brief = structured_invoke(MarketBrief, system=BRIEF_SYSTEM, user=user)
    brief.role = state.get("role") or brief.role
    brief.location = state.get("location") or brief.location
    brief.run_notes.postings_analysed = analysis.demand.n_postings
    brief.run_notes.fetch_retries_used = int(state.get("fetch_retries") or 0)
    if not brief.run_notes.answers_given:
        brief.run_notes.answers_given = run_notes.answers_given
    if not brief.run_notes.assumptions:
        brief.run_notes.assumptions = run_notes.assumptions
    if not brief.run_notes.data_warnings:
        brief.run_notes.data_warnings = run_notes.data_warnings

    markdown = render_markdown(brief, analysis)

    if store is not None:
        user_id = state.get("user_id") or "default"
        store.put(
            PREF_NAMESPACE(user_id),
            "preferences",
            {
                "currency": state.get("currency"),
                "last_role": state.get("role"),
                "last_location": state.get("location"),
            },
        )

    return {"brief": brief.model_dump(), "brief_markdown": markdown}


def render_markdown(brief: MarketBrief, analysis: MergedAnalysis | None = None) -> str:
    lines: list[str] = []
    lines.append(f"# Talent market brief — {brief.role}, {brief.location}")
    lines.append("")
    lines.append("## Summary")
    lines.append(brief.summary)
    lines.append("")
    lines.append("## Insights")
    for insight in brief.insights:
        lines.append(
            f"- **[{insight.confidence}]** {insight.finding} "
            f"_({insight.n_postings} postings; {insight.why_this_confidence})_"
        )
    lines.append("")
    lines.append("## Recommendations")
    rec = brief.recommendations
    lines.append(f"- **Job title:** {rec.suggested_job_title}")
    lines.append(f"- **Salary band:** {rec.salary_band}")
    lines.append(f"- **Lead the JD with:** {', '.join(rec.top_skills_for_jd)}")
    lines.append("")
    lines.append("## Hiring outlook")
    lines.append(f"**{brief.hiring_outlook.label}** — {brief.hiring_outlook.reason}")
    lines.append("")
    if analysis:
        pay = analysis.compensation
        lines.append("## Evidence snapshot")
        lines.append(f"- Postings analysed: **{analysis.demand.n_postings}**")
        lines.append(f"- Unique employers: **{analysis.demand.n_unique_employers}**")
        if pay.median is not None:
            lines.append(
                f"- Pay ({pay.currency} / year, n={pay.n_with_salary}, "
                f"{pay.share_disclosing_pay:.0%} disclose): "
                f"P25 {format_money(pay.p25, pay.currency)} · "
                f"median {format_money(pay.median, pay.currency)} · "
                f"P75 {format_money(pay.p75, pay.currency)}"
            )
        else:
            lines.append("- Pay: insufficient disclosed salaries")
        if analysis.demand.top_employers:
            top = ", ".join(
                f"{e.name} ({e.posting_count})" for e in analysis.demand.top_employers[:5]
            )
            lines.append(f"- Top employers: {top}")
        lines.append("")
    notes = brief.run_notes
    lines.append("## Run notes")
    if notes.questions_asked:
        lines.append("**Questions asked**")
        for q in notes.questions_asked:
            lines.append(f"- {q}")
        lines.append(f"**Answers:** {notes.answers_given or '—'}")
    else:
        lines.append("- No clarifying questions (request was clear).")
    lines.append(f"- Postings analysed: {notes.postings_analysed}")
    lines.append(f"- Broaden retries used: {notes.fetch_retries_used}")
    if notes.assumptions:
        lines.append("**Assumptions**")
        for a in notes.assumptions:
            lines.append(f"- {a}")
    if notes.data_warnings:
        lines.append("**Warnings**")
        for w in notes.data_warnings:
            lines.append(f"- {w}")
    lines.append("")
    return "\n".join(lines)
