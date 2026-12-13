"""Step 3 — the model calls search_jobs; we dedupe, check relevance, and broaden if needed."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from talent_scout.analytics import RELEVANCE_MIN, merge_postings, relevance_score
from talent_scout.llm_utils import invoke_with_tools
from talent_scout.schemas import JobPosting, SearchPlan
from talent_scout.state import AgentState
from talent_scout.tools.adzuna import search_jobs

MAX_TOOL_ROUNDS = 4     # model <-> tool loop cap
MAX_TOOL_CALLS = 8      # hard cap on API queries per fetch attempt
SENIORITY = re.compile(r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff)\b", re.I)


def plan_of(state: AgentState) -> SearchPlan:
    raw = state.get("search_plan") or {}
    return raw if isinstance(raw, SearchPlan) else SearchPlan.model_validate(raw)


def relevant_of(state: AgentState) -> list[dict[str, Any]]:
    """Postings whose TITLE matches the plan's title variants (cheap, deterministic filter)."""
    plan = plan_of(state)
    return [
        p
        for p in state.get("postings") or []
        if relevance_score(p.get("title", ""), plan.title_variants) >= RELEVANCE_MIN
    ]


def _signature(args: dict[str, Any]) -> str:
    keys = ("query", "location", "country", "days", "distance_km", "page")
    return json.dumps({k: args.get(k) for k in keys}, sort_keys=True, default=str)


def fetch_postings(state: AgentState) -> dict[str, Any]:
    plan = plan_of(state)
    retries = int(state.get("fetch_retries") or 0)
    done = set(state.get("queries_run") or [])
    have = state.get("postings") or []

    instruction = f"""You are gathering live job postings via the search_jobs tool.

Search plan (JSON):
{json.dumps(plan.model_dump(), indent=2)}

Call search_jobs:
- ONE call per title variant in title_variants (start with the most specific). Several calls at once is fine.
- location = "{plan.location}", country = "{plan.country_code}", days = {plan.days_back}, distance_km = {plan.distance_km}
- results_per_page = 50. Request page 2 for a title only if page 1 was full and you need more volume (target {plan.target_postings}).
- Do not repeat a query that was already run. Do not invent postings.
- If a call returns an error, try ONE adjusted call; otherwise stop.

This is fetch attempt {retries + 1}. Postings collected so far: {len(have)}.
Queries already run: {sorted(done) or 'none'}.
When you have enough or the plan is exhausted, reply with a one-line status and no tool calls.
"""
    messages: list[Any] = [
        SystemMessage(content="You fetch job postings using tools. Prefer tool calls over guessing."),
        HumanMessage(content=instruction),
    ]

    collected: list[dict[str, Any]] = []
    new_queries: list[str] = []
    errors: list[str] = []
    warnings: list[str] = []

    try:
        for _ in range(MAX_TOOL_ROUNDS):
            ai: AIMessage = invoke_with_tools(messages, [search_jobs])
            messages.append(ai)
            tool_calls = getattr(ai, "tool_calls", None) or []
            if not tool_calls:
                break
            for call in tool_calls:
                name = call.get("name") if isinstance(call, dict) else getattr(call, "name", "")
                args = dict((call.get("args") if isinstance(call, dict) else getattr(call, "args", {})) or {})
                call_id = call.get("id") if isinstance(call, dict) else getattr(call, "id", "")
                args.setdefault("location", plan.location)
                args.setdefault("country", plan.country_code)
                sig = _signature(args)
                if name != "search_jobs":
                    msg = json.dumps({"error": f"unknown tool {name}"})
                elif sig in done or sig in new_queries:
                    msg = json.dumps({"skipped": "identical query already run"})
                elif len(new_queries) >= MAX_TOOL_CALLS:
                    msg = json.dumps({"skipped": "query budget exhausted"})
                else:
                    new_queries.append(sig)
                    try:
                        result = search_jobs.invoke(args)
                        rows = result.get("results") or []
                        collected.extend(rows)
                        msg = json.dumps({
                            "returned": result.get("returned"),
                            "count_reported": result.get("count_reported"),
                            "page": result.get("page"),
                            "sample_titles": [r.get("title") for r in rows[:5]],
                        })
                    except Exception as exc:  # noqa: BLE001
                        errors.append(str(exc))
                        msg = json.dumps({"error": str(exc)})
                messages.append(ToolMessage(content=msg, tool_call_id=call_id))
            if len(merge_postings(have, collected)) >= plan.target_postings or len(new_queries) >= MAX_TOOL_CALLS:
                break
    except Exception as exc:  # noqa: BLE001 - model/tool-binding failure must not kill the run
        warnings.append(f"fetch_postings: model tool-calling failed ({type(exc).__name__}: {str(exc)[:200]})")

    if not new_queries:  # model never searched (or failed): run the plan ourselves
        warnings.append("fetch_postings: model made no tool calls; ran the plan queries directly")
        for variant in plan.title_variants[:3]:
            args = {"query": variant, "location": plan.location, "country": plan.country_code,
                    "days": plan.days_back, "distance_km": plan.distance_km, "page": 1}
            sig = _signature(args)
            if sig in done:
                continue
            new_queries.append(sig)
            try:
                collected.extend(search_jobs.invoke({**args, "results_per_page": 50}).get("results") or [])
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

    validated: list[dict[str, Any]] = []
    for row in collected:
        try:
            validated.append(JobPosting.model_validate(row).model_dump())
        except Exception:  # noqa: BLE001 - skip malformed rows rather than fail
            continue

    if errors:
        warnings.append("Jobs API errors: " + "; ".join(dict.fromkeys(errors[:3])))
    if not validated and not have:
        warnings.append("No postings returned from Adzuna for this plan.")

    return {
        "postings": validated,          # the merge_postings reducer dedupes against earlier fetches
        "queries_run": new_queries,
        "last_fetch_error": errors[-1] if errors else "",
        "data_warnings": warnings,
    }


def broaden_search(state: AgentState) -> dict[str, Any]:
    """Widen the plan, then the graph routes back to fetch. At most twice."""
    plan = plan_of(state)
    retries = int(state.get("fetch_retries") or 0) + 1
    changes: list[str] = []

    plan.days_back = min(max(plan.days_back * 2, 60), 180)
    changes.append(f"time window {plan.days_back} days")

    stripped = SENIORITY.sub("", state.get("role") or "").strip()
    if stripped and stripped.lower() not in {t.lower() for t in plan.title_variants}:
        plan.title_variants = [*plan.title_variants, stripped][:6]
        changes.append(f"added title variant '{stripped}'")

    if retries == 1:
        plan.distance_km = max(plan.distance_km or 25, 50)
        changes.append(f"radius {plan.distance_km} km")
    elif plan.broader_location:
        plan.location = plan.broader_location
        changes.append(f"location widened to '{plan.broader_location}'")
    else:
        plan.distance_km = 100
        changes.append("radius 100 km")

    note = f"Search broadened (retry {retries}/2) because too few relevant postings: " + "; ".join(changes)
    plan.broaden_notes = note
    return {
        "search_plan": plan.model_dump(),
        "fetch_retries": retries,
        "broaden_history": list(state.get("broaden_history") or []) + [note],
        "assumptions": [note],
    }