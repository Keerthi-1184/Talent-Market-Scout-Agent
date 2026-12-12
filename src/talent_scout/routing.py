"""Conditional-edge functions. Routing lives in the graph, not inside node prose."""

from __future__ import annotations

from talent_scout.nodes.fetch import MIN_POSTINGS
from talent_scout.state import AgentState

MAX_FETCH_RETRIES = 2


def route_after_intake(state: AgentState) -> str:
    if state.get("needs_clarification"):
        return "clarify"
    return "plan_search"


def route_after_clarify(state: AgentState) -> str:
    # Second pause if the answers were still vague (capped inside the node).
    if state.get("needs_clarification"):
        return "clarify"
    return "plan_search"


def route_after_fetch(state: AgentState) -> str:
    n = len(state.get("postings") or [])
    retries = int(state.get("fetch_retries") or 0)
    if n < MIN_POSTINGS and retries < MAX_FETCH_RETRIES:
        return "broaden_search"
    return "dispatch_analysis"
