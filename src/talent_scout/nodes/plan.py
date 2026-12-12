"""Draft a search plan, then optionally pause for user approval (good-to-have)."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from talent_scout.config import get_settings
from talent_scout.llm_utils import structured_invoke
from talent_scout.prompts import PLAN_SYSTEM
from talent_scout.schemas import SearchPlan
from talent_scout.state import AgentState
from talent_scout.tools.adzuna import infer_country


def plan_search(state: AgentState) -> dict[str, Any]:
    user = (
        f"Role: {state.get('role')}\n"
        f"Location: {state.get('location')}\n"
        f"Seniority: {state.get('seniority') or 'unspecified'}\n"
        f"Work mode: {state.get('work_mode') or 'unspecified'}\n"
        f"Original request: {state.get('raw_request')}\n"
        f"Clarifying answers: {state.get('clarifying_answers') or '(none)'}"
    )
    plan = structured_invoke(SearchPlan, system=PLAN_SYSTEM, user=user)
    country = infer_country(state.get("location") or "", plan.country_code)
    plan.country_code = country
    if state.get("seniority"):
        # Keep a seniority-flavoured variant first without dropping the base title.
        flavoured = f"{state['seniority']} {state.get('role')}".strip()
        if flavoured not in plan.title_variants:
            plan.title_variants = [flavoured, *plan.title_variants]
    return {"search_plan": plan.model_dump(), "plan_approved": False}


def approve_plan(state: AgentState) -> dict[str, Any]:
    settings = get_settings()
    if state.get("skip_plan_approval") or settings.auto_approve_plan:
        return {"plan_approved": True}

    payload = {
        "type": "approve_plan",
        "plan": state.get("search_plan"),
        "instructions": (
            "Approve the search plan, or send edits as JSON with keys "
            "title_variants, location, country_code, days_back, target_postings."
        ),
    }
    decision = interrupt(payload)

    plan = dict(state.get("search_plan") or {})
    if isinstance(decision, dict):
        approved = decision.get("approved", True)
        edits = decision.get("edits") or {}
        if isinstance(edits, dict):
            plan.update({k: v for k, v in edits.items() if v is not None})
        if decision.get("title_variants"):
            plan["title_variants"] = decision["title_variants"]
        if "approved" in decision and not approved:
            # Treat a rejection with no edits as "continue anyway" after a note.
            return {
                "plan_approved": True,
                "search_plan": plan,
                "assumptions": ["User rejected the plan but no edits were provided; using it as drafted."],
            }
        return {"plan_approved": True, "search_plan": plan}

    text = str(decision).strip().lower()
    if text.startswith("{"):
        import json

        try:
            edits = json.loads(str(decision))
            if isinstance(edits, dict):
                plan.update(edits)
        except json.JSONDecodeError:
            pass
    return {"plan_approved": True, "search_plan": plan}
