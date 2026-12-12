"""Structured-output helper with a retry, then a fallback model."""

from __future__ import annotations

from typing import TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from talent_scout.config import build_llm

T = TypeVar("T", bound=BaseModel)


def structured_invoke(
    schema: type[T],
    *,
    system: str,
    user: str,
    temperature: float = 0,
) -> T:
    messages: list[BaseMessage] = [
        SystemMessage(content=system),
        HumanMessage(content=user),
    ]
    last_error: Exception | None = None
    for fallback in (False, True):
        try:
            llm = build_llm(fallback=fallback, temperature=temperature)
            return llm.with_structured_output(schema).invoke(messages)  # type: ignore[return-value]
        except Exception as exc:  # noqa: BLE001 — we retry then raise
            last_error = exc
            continue
    raise RuntimeError(f"Structured LLM output failed: {last_error}") from last_error
