"""Assemble the StateGraph: nodes, edges, checkpointer, long-term store."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from talent_scout.nodes.analyze import analyze_batch, fanout_or_merge, merge_analysis
from talent_scout.nodes.brief import write_brief
from talent_scout.nodes.clarify import clarify
from talent_scout.nodes.fetch import broaden_search, fetch_postings
from talent_scout.nodes.intake import intake
from talent_scout.nodes.plan import approve_plan, plan_search
from talent_scout.routing import route_after_clarify, route_after_fetch, route_after_intake
from talent_scout.state import AgentState


def _dispatch_analysis(state: AgentState) -> dict:
    """No-op node so we can fan-out with Send from a named step."""
    return {}


def build_graph(*, checkpointer: MemorySaver | None = None, store: InMemoryStore | None = None):
    checkpointer = checkpointer or MemorySaver()
    store = store or InMemoryStore()

    builder = StateGraph(AgentState)

    builder.add_node("intake", intake)
    builder.add_node("clarify", clarify)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_plan", approve_plan)
    builder.add_node("fetch_postings", fetch_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("dispatch_analysis", _dispatch_analysis)
    builder.add_node("analyze_batch", analyze_batch)
    builder.add_node("merge_analysis", merge_analysis)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_conditional_edges(
        "clarify",
        route_after_clarify,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("plan_search", "approve_plan")
    builder.add_edge("approve_plan", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {
            "broaden_search": "broaden_search",
            "dispatch_analysis": "dispatch_analysis",
        },
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_conditional_edges(
        "dispatch_analysis",
        fanout_or_merge,
        ["analyze_batch", "merge_analysis"],
    )
    builder.add_edge("analyze_batch", "merge_analysis")
    builder.add_edge("merge_analysis", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=checkpointer, store=store)


# Module-level compiled graph for UIs that import a singleton.
# Streamlit should still wrap this with @st.cache_resource so MemorySaver survives reruns.
memory = MemorySaver()
store = InMemoryStore()
graph = build_graph(checkpointer=memory, store=store)
