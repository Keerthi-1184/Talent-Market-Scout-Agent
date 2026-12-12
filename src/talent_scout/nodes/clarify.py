"""Step 2 — pause with interrupt(); resume via Command(resume=...)."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from talent_scout.llm_utils import structured_invoke
from talent_scout.prompts import INTAKE_SYSTEM
from talent_scout.schemas import IntakeExtract
from talent_scout.state import AgentState


def clarify(state: AgentState) -> dict[str, Any]:
    payload = {
        "type": "clarify",
        "questions": state.get("clarifying_questions") or [],
        "reason": "The hiring request is too vague to search the market well.",
        "role_so_far": state.get("role") or "",
        "location_so_far": state.get("location") or "",
    }
    # interrupt() raises a graph interrupt. On resume, it *returns* the
    # value passed to Command(resume=...).
    answers = interrupt(payload)

    if isinstance(answers, dict):
        answer_text = answers.get("text") or str(answers)
    else:
        answer_text = str(answers)

    combined = (
        f"Original request: {state.get('raw_request', '')}\n"
        f"Previous extract: role={state.get('role')!r}, location={state.get('location')!r}, "
        f"seniority={state.get('seniority')!r}\n"
        f"Questions asked: {state.get('clarifying_questions')}\n"
        f"User answers: {answer_text}"
    )
    extract = structured_invoke(
        IntakeExtract,
        system=INTAKE_SYSTEM
        + "\nThe user has now answered clarifying questions. Re-extract. "
        "If answers are still vague, set is_ambiguous true and ask remaining questions. "
        "If we already asked twice, prefer proceeding with explicit assumptions.",
        user=combined,
    )

    rounds = int(state.get("clarify_rounds") or 0) + 1
    still_vague = bool(extract.is_ambiguous) and rounds < 2
    assumptions: list[str] = []
    role = (extract.role or state.get("role") or "").strip()
    location = (extract.location or state.get("location") or "").strip()

    if still_vague:
        questions = list(extract.clarifying_questions)[:3] or [
            "Please specify the exact job title and the city (not just the region)."
        ]
    else:
        questions = []
        if extract.is_ambiguous:
            assumptions.append(
                "Proceeding after two clarification rounds; remaining ambiguity is noted."
            )
        if not role:
            role = "software engineer"
            assumptions.append("Role was still unclear; assumed software engineer.")
        if not location:
            location = "United States"
            assumptions.append("Location was still unclear; assumed United States.")

    asked = list(state.get("asked_questions") or [])
    for q in state.get("clarifying_questions") or []:
        if q not in asked:
            asked.append(q)

    return {
        "clarifying_answers": answer_text,
        "asked_questions": asked,
        "clarify_rounds": rounds,
        "role": role,
        "location": location,
        "seniority": extract.seniority or state.get("seniority") or "",
        "work_mode": extract.work_mode or state.get("work_mode") or "unspecified",
        "currency": extract.currency or state.get("currency") or "USD",
        "needs_clarification": still_vague,
        "clarifying_questions": questions,
        "assumptions": assumptions,
    }
