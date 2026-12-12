"""Step 3 — the model calls search_jobs; we dedupe and optionally broaden."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from talent_scout.config import build_llm
from talent_scout.schemas import JobPosting, SearchPlan
from talent_scout.state import AgentState
from talent_scout.tools.adzuna import search_jobs

MIN_POSTINGS = 15
MAX_TOOL_ROUNDS = 6


def _plan(state: AgentState) -> SearchPlan:
    raw = state.get("search_plan") or {}
    if isinstance(raw, SearchPlan):
        return raw
    return SearchPlan.model_validate(raw)


def _dedupe(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    unique: list[dict[str, Any]] = []
    for item in postings:
        pid = str(item.get("id") or "")
        key = (
            (item.get("title") or "").strip().lower(),
            (item.get("company") or "").strip().lower(),
            (item.get("location") or "").strip().lower(),
        )
        if pid and pid in seen_ids:
            continue
        if key in seen_keys and any(key):
            continue
        if pid:
            seen_ids.add(pid)
        seen_keys.add(key)
        unique.append(item)
    return unique


def fetch_postings(state: AgentState) -> dict[str, Any]:
    plan = _plan(state)
    llm = build_llm(temperature=0)
    llm_with_tools = llm.bind_tools([search_jobs])

    instruction = f"""You are gathering live job postings via the search_jobs tool.

Search plan (JSON):
{json.dumps(plan.model_dump(), indent=2)}

Call search_jobs one or more times:
- Use the title_variants as `query` values (start with the most specific).
- location = "{plan.location}"
- country = "{plan.country_code}"
- days = {plan.days_back}
- results_per_page = 50
- Request additional pages if you need more volume, up to the target of {plan.target_postings}.

Stop calling tools when you have enough results or the queries are exhausted.
If a tool call errors, try a broader query rather than repeating the same call.
"""

    messages: list[Any] = [
        SystemMessage(content="You fetch job postings using tools. Prefer tool calls over guessing."),
        HumanMessage(content=instruction),
    ]

    collected: list[dict[str, Any]] = []
    errors: list[str] = []

    for _ in range(MAX_TOOL_ROUNDS):
        ai: AIMessage = llm_with_tools.invoke(messages)  # type: ignore[assignment]
        messages.append(ai)
        tool_calls = getattr(ai, "tool_calls", None) or []
        if not tool_calls:
            break
        for call in tool_calls:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", "")
            args = call.get("args") if isinstance(call, dict) else getattr(call, "args", {})
            call_id = call.get("id") if isinstance(call, dict) else getattr(call, "id", "")
            if name != "search_jobs":
                messages.append(
                    ToolMessage(
                        content=json.dumps({"error": f"unknown tool {name}"}),
                        tool_call_id=call_id,
                    )
                )
                continue
            try:
                result = search_jobs.invoke(args)
                rows = result.get("results") or []
                collected.extend(rows)
                # Keep the tool response small so the model can plan the next call.
                summary = {
                    "returned": result.get("returned"),
                    "count_reported": result.get("count_reported"),
                    "page": result.get("page"),
                    "sample_titles": [r.get("title") for r in rows[:5]],
                }
                messages.append(
                    ToolMessage(content=json.dumps(summary), tool_call_id=call_id)
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))
                messages.append(
                    ToolMessage(
                        content=json.dumps({"error": str(exc)}),
                        tool_call_id=call_id,
                    )
                )
        if len(_dedupe(collected)) >= plan.target_postings:
            break

    unique = _dedupe(collected)
    warnings = []
    if errors:
        warnings.append("Jobs API errors: " + "; ".join(errors[:3]))
    if not unique:
        warnings.append("No postings returned from Adzuna for this plan.")

    # Validate through the Pydantic model so later nodes see a consistent shape.
    validated = [JobPosting.model_validate(row).model_dump() for row in unique]
    return {
        "postings": validated,
        "last_fetch_error": errors[-1] if errors else "",
        "data_warnings": warnings,
        "batch_analyses": [],  # reset before the next map-reduce
    }


def broaden_search(state: AgentState) -> dict[str, Any]:
    """Widen the plan, then the graph routes back to fetch. At most twice."""
    plan = _plan(state)
    retries = int(state.get("fetch_retries") or 0) + 1
    notes = []

    if retries == 1:
        plan.days_back = max(plan.days_back, 90)
        extras = [
            state.get("role") or "",
            (state.get("role") or "") + " jobs",
        ]
        for extra in extras:
            extra = extra.strip()
            if extra and extra.lower() not in {t.lower() for t in plan.title_variants}:
                plan.title_variants.append(extra)
        notes.append(
            "Broadened search: extended date window to 90 days and added looser title variants."
        )
    else:
        plan.days_back = max(plan.days_back, 180)
        # Drop city specificity — search the country / larger region.
        loc = (state.get("location") or plan.location).lower()
        if plan.country_code == "in":
            plan.location = "India"
        elif plan.country_code == "us":
            if "texas" in loc or "austin" in loc or "dallas" in loc or "houston" in loc:
                plan.location = "Texas"
            else:
                plan.location = "United States"
        elif plan.country_code == "gb":
            plan.location = "UK"
        notes.append(
            f"Broadened search: location now '{plan.location}', window {plan.days_back} days."
        )

    plan.broaden_notes = " ".join(notes)
    return {
        "search_plan": plan.model_dump(),
        "fetch_retries": retries,
        "broaden_history": list(state.get("broaden_history") or []) + notes,
        "assumptions": notes,
    }
