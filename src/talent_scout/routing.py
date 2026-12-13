"""Conditional-edge functions. Routing lives in the graph, not inside node prose."""

from __future__ import annotations

from talent_scout.nodes.fetch import plan_of, relevant_of
from talent_scout.state import AgentState

MAX_FETCH_RETRIES = 2


def route_after_intake(state: AgentState) -> str:
    """Decision 1: request clear? -> skip the pause, or ask the user."""
    if state.get("needs_clarification"):
        return "clarify"
    return "plan_search"


def route_after_clarify(state: AgentState) -> str:
    # Second clarify pause if the answers were still vague (capped inside the node).
    if state.get("needs_clarification"):
        return "clarify"
    return "plan_search"


def route_after_fetch(state: AgentState) -> str:
    """Decision 2: enough RELEVANT postings? -> analyse, or broaden and refetch (max twice)."""
    enough = len(relevant_of(state)) >= plan_of(state).min_relevant
    retries = int(state.get("fetch_retries") or 0)
    if not enough and retries < MAX_FETCH_RETRIES:
        return "broaden_search"
    return "dispatch_analysis"