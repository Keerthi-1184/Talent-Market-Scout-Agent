"""Draft a search plan, then optionally pause for user approval (good-to-have)."""

from __future__ import annotations

import json
from typing import Any

from langgraph.types import interrupt

from talent_scout.config import get_settings
from talent_scout.llm_utils import StructuredOutputError, structured_invoke
from talent_scout.prompts import PLAN_SYSTEM
from talent_scout.schemas import SearchPlan
from talent_scout.state import AgentState
from talent_scout.tools.adzuna import infer_country

EDITABLE = {"title_variants", "location", "country_code", "days_back", "target_postings",
            "distance_km", "min_relevant", "broader_location"}


def _rule_based_plan(state: AgentState, country: str) -> SearchPlan:
    role = state.get("role") or "software engineer"
    seniority = (state.get("seniority") or "").strip()
    variants = ([f"{seniority} {role}".strip()] if seniority else []) + [role]
    return SearchPlan(
        title_variants=variants,
        location=state.get("location") or "",
        country_code=country,
        distance_km=25,
        broaden_notes="Rule-based plan (LLM planner unavailable).",
    )


def plan_search(state: AgentState) -> dict[str, Any]:
    user = (
        f"Role: {state.get('role')}\n"
        f"Location: {state.get('location')}\n"
        f"Seniority: {state.get('seniority') or 'unspecified'}\n"
        f"Work mode: {state.get('work_mode') or 'unspecified'}\n"
        f"Original request: {state.get('raw_request')}\n"
        f"Clarifying answers: {state.get('clarifying_answers') or '(none)'}"
    )
    warnings: list[str] = []
    assumptions: list[str] = []
    location = state.get("location") or ""
    inferred = infer_country(location)

    try:
        plan = structured_invoke(SearchPlan, system=PLAN_SYSTEM, user=user)
    except StructuredOutputError as exc:
        warnings.append(f"plan_search: LLM failed ({exc}); used rule-based plan")
        plan = _rule_based_plan(state, inferred or "us")

    country = infer_country(location, plan.country_code) or inferred
    if country is None:
        country = "us"
        assumptions.append(
            f"Could not determine the country for '{location}'; defaulted to the US market."
        )
    plan.country_code = country
    plan.location = plan.location or location

    if state.get("seniority"):
        flavoured = f"{state['seniority']} {state.get('role')}".strip()
        if flavoured.lower() not in {t.lower() for t in plan.title_variants}:
            plan.title_variants = [flavoured, *plan.title_variants][:6]
    return {
        "search_plan": plan.model_dump(),
        "plan_approved": False,
        "assumptions": assumptions,
        "data_warnings": warnings,
    }


def approve_plan(state: AgentState) -> dict[str, Any]:
    settings = get_settings()
    if state.get("skip_plan_approval") or settings.auto_approve_plan:
        return {"plan_approved": True}

    payload = {
        "type": "approve_plan",
        "plan": state.get("search_plan"),
        "instructions": (
            "Approve the search plan, or send edits as JSON with keys "
            "title_variants, location, country_code, days_back, target_postings, "
            "distance_km, min_relevant."
        ),
    }
    decision = interrupt(payload)

    plan = dict(state.get("search_plan") or {})
    edits: dict[str, Any] = {}
    if isinstance(decision, dict):
        raw_edits = decision.get("edits") or {}
        edits = dict(raw_edits) if isinstance(raw_edits, dict) else {}
        if decision.get("title_variants"):
            edits["title_variants"] = decision["title_variants"]
    elif isinstance(decision, str) and decision.strip().startswith("{"):
        try:
            parsed = json.loads(decision)
            edits = parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            pass

    edits = {k: v for k, v in edits.items() if k in EDITABLE and v is not None}
    note = "Search plan approved by user."
    if edits:
        try:
            plan = SearchPlan.model_validate({**plan, **edits}).model_dump()
            note = f"Search plan edited by user: {sorted(edits)}."
        except Exception as exc:  # noqa: BLE001
            note = f"User plan edit was invalid ({exc}); kept the original plan."
    return {"plan_approved": True, "search_plan": plan, "assumptions": [note]}