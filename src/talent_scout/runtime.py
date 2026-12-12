"""Shared helpers for invoking the graph and reading interrupt payloads."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from langgraph.types import Command

from talent_scout.graph import graph as default_graph


def new_thread_id() -> str:
    return str(uuid4())


def config_for(thread_id: str, user_id: str = "default") -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id, "user_id": user_id}}


def start_run(
    raw_request: str,
    *,
    thread_id: str,
    user_id: str = "default",
    skip_plan_approval: bool = False,
    compiled=None,
) -> dict[str, Any]:
    app = compiled or default_graph
    return app.invoke(
        {
            "raw_request": raw_request,
            "user_id": user_id,
            "skip_plan_approval": skip_plan_approval,
            "asked_questions": [],
            "clarifying_answers": "",
            "broaden_history": [],
        },
        config_for(thread_id, user_id),
    )


def resume_run(
    value: Any,
    *,
    thread_id: str,
    user_id: str = "default",
    compiled=None,
) -> dict[str, Any]:
    app = compiled or default_graph
    return app.invoke(Command(resume=value), config_for(thread_id, user_id))


def pending_interrupt(thread_id: str, user_id: str = "default", compiled=None) -> dict[str, Any] | None:
    app = compiled or default_graph
    snapshot = app.get_state(config_for(thread_id, user_id))
    if snapshot is None:
        return None
    interrupts = list(getattr(snapshot, "interrupts", None) or [])
    if not interrupts:
        for task in getattr(snapshot, "tasks", None) or []:
            interrupts.extend(getattr(task, "interrupts", None) or [])
    if not interrupts:
        return None
    payload = interrupts[0]
    value = getattr(payload, "value", payload)
    return value if isinstance(value, dict) else {"type": "unknown", "raw": value}
