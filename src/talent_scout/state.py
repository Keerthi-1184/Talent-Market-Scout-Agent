"""Typed LangGraph state.

Every field is listed so you can explain the graph field-by-field in an interview.
Reducers (`operator.add`) are used only where parallel nodes append results.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from talent_scout.schemas import (
    BatchAnalysis,
    JobPosting,
    MarketBrief,
    MergedAnalysis,
    SearchPlan,
)


class AgentState(TypedDict, total=False):
    # --- intake ---
    raw_request: str
    role: str
    location: str
    seniority: str
    work_mode: str
    currency: str

    # --- human-in-the-loop: clarify ---
    needs_clarification: bool
    clarifying_questions: list[str]
    asked_questions: list[str]
    clarifying_answers: str
    clarify_rounds: int

    # --- search ---
    search_plan: SearchPlan | dict[str, Any]
    plan_approved: bool
    skip_plan_approval: bool

    # Postings are replaced on each fetch (not appended), so no add reducer.
    postings: list[JobPosting] | list[dict[str, Any]]
    fetch_retries: int
    last_fetch_error: str
    broaden_history: list[str]

    # --- analysis (map-reduce) ---
    batch_analyses: Annotated[list[BatchAnalysis | dict[str, Any]], operator.add]
    merged_analysis: MergedAnalysis | dict[str, Any]

    # --- output ---
    brief: MarketBrief | dict[str, Any]
    brief_markdown: str

    # --- cross-cutting ---
    assumptions: Annotated[list[str], operator.add]
    data_warnings: Annotated[list[str], operator.add]
    user_id: str
