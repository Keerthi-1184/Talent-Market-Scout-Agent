"""Step 4 — per-posting LLM tagging in parallel batches (Send); counting is done in code."""

from __future__ import annotations

import json
from typing import Any

from langgraph.types import Send

from talent_scout import analytics
from talent_scout.llm_utils import StructuredOutputError, structured_invoke
from talent_scout.nodes.fetch import plan_of, relevant_of
from talent_scout.prompts import BATCH_ANALYSIS_SYSTEM
from talent_scout.schemas import BatchAnalysis
from talent_scout.skills import keyword_skills
from talent_scout.state import AgentState
from talent_scout.tools.adzuna import infer_country

BATCH_THRESHOLD = 200   # spec: split only when there are more than 200 postings
BATCH_SIZE = 100        # postings per LLM call when splitting
DESCRIPTION_CHARS = 600
EMPTY_BATCH_ROUTE = "merge_analysis"


def chunk_postings(postings: list[dict], threshold: int | None = None, size: int | None = None) -> list[list[dict]]:
    threshold = BATCH_THRESHOLD if threshold is None else threshold
    size = BATCH_SIZE if size is None else size
    if not postings:
        return []
    if len(postings) <= threshold:
        return [postings]
    return [postings[i : i + size] for i in range(0, len(postings), size)]


def fanout_or_merge(state: AgentState) -> list[Send] | str:
    batches = chunk_postings(relevant_of(state), BATCH_THRESHOLD, BATCH_SIZE)
    if not batches:
        return EMPTY_BATCH_ROUTE
    return [
        Send(
            "analyze_batch",
            {"batch_index": i, "postings": batch, "role": state.get("role"), "location": state.get("location")},
        )
        for i, batch in enumerate(batches)
    ]


def analyze_batch(state: dict[str, Any]) -> dict[str, Any]:
    idx = int(state.get("batch_index") or 0)
    postings: list[dict] = state.get("postings") or []
    items = [
        {"id": p["id"], "title": p["title"], "company": p["company"],
         "description": (p.get("description") or "")[:DESCRIPTION_CHARS]}
        for p in postings
    ]
    user = (
        f"TARGET ROLE: {state.get('role')} in {state.get('location')}\n"
        f"Batch {idx}, {len(items)} postings.\n\nPOSTINGS (JSON):\n"
        + json.dumps(items, ensure_ascii=False)
    )
    results: dict[str, dict] = {}
    warnings: list[str] = []
    try:
        analysis = structured_invoke(BatchAnalysis, system=BATCH_ANALYSIS_SYSTEM, user=user)
        valid = {str(p["id"]) for p in postings}
        for tag in analysis.postings:
            if str(tag.id) in valid:
                results[str(tag.id)] = {"relevant": tag.relevant, "skills": tag.skills, "source": "llm"}
    except StructuredOutputError as exc:
        warnings.append(f"analyze_batch[{idx}]: LLM failed ({exc}); keyword fallback used")

    missing = 0
    for p in postings:  # anything the LLM skipped gets a deterministic keyword scan
        pid = str(p["id"])
        if pid not in results:
            missing += 1
            results[pid] = {
                "relevant": True,
                "skills": keyword_skills(p.get("title", ""), p.get("description", "")),
                "source": "keyword_fallback",
            }
    if missing and not warnings:
        warnings.append(f"analyze_batch[{idx}]: {missing} postings missing from LLM output; keyword fallback used")
    return {"batch_analyses": [{"batch_index": idx, "items": results}], "data_warnings": warnings}


def merge_analysis(state: AgentState) -> dict[str, Any]:
    merged: dict[str, dict] = {}
    for batch in sorted(state.get("batch_analyses") or [], key=lambda b: b["batch_index"]):
        merged.update(batch["items"])

    plan = state.get("search_plan") or {}
    country = plan.get("country_code") or infer_country(state.get("location") or "") or "us"
    stats = analytics.compute_stats(
        relevant_of(state),
        merged,
        role=state.get("role") or "",
        location=state.get("location") or "",
        country=country,
        target_currency=state.get("currency") or None,
        n_fetched=len(state.get("postings") or []),
    )

    warnings: list[str] = []
    assumptions: list[str] = []
    if stats.n_relevant == 0:
        warnings.append("No relevant postings to analyse.")
    elif stats.n_salary == 0:
        warnings.append("No postings disclose employer-stated pay; salary band omitted.")
    if stats.n_relevant and not state.get("currency"):
        assumptions.append(f"Reporting currency {stats.salary_currency} assumed from the '{country}' market.")
    return {"merged_analysis": stats.model_dump(), "data_warnings": warnings, "assumptions": assumptions}