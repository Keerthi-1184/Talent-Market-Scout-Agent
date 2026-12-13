"""Typed LangGraph state.

Every field is listed so you can explain the graph field-by-field in an interview.
Reducers: `operator.add` appends (parallel workers / loops), `merge_postings`
appends AND dedupes (so retries accumulate postings instead of replacing them).
Plain fields are overwritten by the last writer.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from talent_scout.analytics import merge_postings


class AgentState(TypedDict, total=False):
    # --- input / runtime flags ---
    raw_request: str
    user_id: str                  # key for long-term memory (Store)
    skip_plan_approval: bool      # False => second human pause (approve/edit plan)

    # --- intake ---
    role: str
    location: str
    country: str                  # Adzuna market code, "" if not yet known
    seniority: str
    work_mode: str
    currency: str                 # user-stated or remembered; "" => use market default
    currency_explicit: bool       # True only if the USER stated it (what we may remember)

    # --- human-in-the-loop: clarify ---
    needs_clarification: bool     # drives the clarify-or-skip edge
    clarifying_questions: list[str]
    asked_questions: list[str]    # every question ever shown
    clarifying_answers: str       # every answer given (accumulated across rounds)
    clarify_rounds: int           # capped at 2

    # --- search ---
    search_plan: dict[str, Any]   # SearchPlan.model_dump()
    plan_approved: bool
    postings: Annotated[list[dict[str, Any]], merge_postings]  # deduped across retries
    queries_run: Annotated[list[str], operator.add]
    fetch_retries: int            # broaden-and-refetch count (max 2)
    last_fetch_error: str
    broaden_history: list[str]

    # --- analysis (map-reduce via Send) ---
    batch_analyses: Annotated[list[dict[str, Any]], operator.add]
    merged_analysis: dict[str, Any]   # analytics.Stats.model_dump()

    # --- output ---
    brief: dict[str, Any]
    brief_markdown: str

    # --- cross-cutting ---
    assumptions: Annotated[list[str], operator.add]
    data_warnings: Annotated[list[str], operator.add]