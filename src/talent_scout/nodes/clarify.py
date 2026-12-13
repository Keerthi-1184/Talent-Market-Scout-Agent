"""Step 2 — pause with interrupt(); resume via Command(resume=...)."""

from __future__ import annotations

import re
from typing import Any

from langgraph.types import interrupt

from talent_scout.llm_utils import StructuredOutputError, structured_invoke
from talent_scout.nodes.intake import GENERIC_ROLES, US_STATES
from talent_scout.prompts import INTAKE_SYSTEM
from talent_scout.schemas import IntakeExtract
from talent_scout.state import AgentState
from talent_scout.tools.adzuna import infer_country

MAX_CLARIFY_ROUNDS = 2


def _apply_answer(role: str, location: str, answer: str) -> tuple[str, str]:
    """Rule-based merge of the user's answer into role/location (used only if the LLM is down)."""
    parts = [p.strip() for p in re.split(r"[,;\n]", answer) if p.strip()]
    if not parts:
        return role, location
    generic = bool(role) and set(role.lower().split()) <= GENERIC_ROLES
    state_level = location.lower() in US_STATES
    if not role:
        role = parts[0]
        if not location and len(parts) > 1:
            location = parts[1]
    elif not location:
        location = parts[0]
    elif generic and state_level and len(parts) > 1:
        role, location = f"{parts[0]} {role}", parts[1]
    elif generic:
        role = f"{parts[0]} {role}"
    elif state_level:
        location = parts[0]
    return role, location


def clarify(state: AgentState) -> dict[str, Any]:
    payload = {
        "type": "clarify",
        "questions": state.get("clarifying_questions") or [],
        "reason": "The hiring request is too vague to search the market well.",
        "role_so_far": state.get("role") or "",
        "location_so_far": state.get("location") or "",
    }
    # interrupt() stops the run here (state is saved by the checkpointer). When the
    # caller sends Command(resume=...), this node re-runs from the top and interrupt()
    # RETURNS the user's reply. Nothing above this line may have side effects.
    answers = interrupt(payload)

    if isinstance(answers, dict):
        answer_text = str(answers.get("text") or answers)
    else:
        answer_text = str(answers)
    answer_text = answer_text.strip()

    prev_answers = state.get("clarifying_answers") or ""
    all_answers = f"{prev_answers}\n{answer_text}".strip() if prev_answers else answer_text

    asked = list(state.get("asked_questions") or [])
    for q in state.get("clarifying_questions") or []:
        if q not in asked:
            asked.append(q)

    rounds = int(state.get("clarify_rounds") or 0) + 1
    combined = (
        f"Original request: {state.get('raw_request', '')}\n"
        f"Previous extract: role={state.get('role')!r}, location={state.get('location')!r}, "
        f"seniority={state.get('seniority')!r}\n"
        f"Questions asked: {state.get('clarifying_questions')}\n"
        f"User answers: {answer_text}"
    )
    warnings: list[str] = []
    assumptions: list[str] = []
    try:
        extract = structured_invoke(
            IntakeExtract,
            system=INTAKE_SYSTEM
            + "\nThe user has now answered clarifying questions. Re-extract the full request. "
            "If answers are still vague, set is_ambiguous true and ask only what remains. "
            "Combine the original request and the answers (e.g. 'Engineer' + 'software' -> 'Software Engineer').",
            user=combined,
        )
    except StructuredOutputError as exc:
        warnings.append(f"clarify: LLM failed ({exc}); proceeded with original request plus answers")
        new_role, new_location = _apply_answer(state.get("role") or "", state.get("location") or "", answer_text)
        extract = IntakeExtract(role=new_role or None, location=new_location or None, is_ambiguous=False)
        assumptions.append(f"Applied the answer {answer_text!r} with simple rules (LLM unavailable).")

    role = (extract.role or state.get("role") or "").strip()
    location = (extract.location or state.get("location") or "").strip()
    still_vague = bool(extract.is_ambiguous) and rounds < MAX_CLARIFY_ROUNDS

    if still_vague:
        questions = list(extract.clarifying_questions)[:3] or [
            "Please specify the exact job title and the city (not just the region)."
        ]
    else:
        questions = []
        if extract.is_ambiguous:
            assumptions.append(
                "Proceeding after two clarification rounds; the request may still be somewhat ambiguous."
            )
        if not role:
            role = "software engineer"
            assumptions.append("Role was still unclear; assumed software engineer.")
        if not location:
            location = "United States"
            assumptions.append("Location was still unclear; assumed United States.")

    currency = (extract.currency or state.get("currency") or "").strip().upper()
    return {
        "clarifying_answers": all_answers,
        "asked_questions": asked,
        "clarify_rounds": rounds,
        "role": role,
        "location": location,
        "country": infer_country(location) or "",
        "seniority": extract.seniority or state.get("seniority") or "",
        "work_mode": extract.work_mode if extract.work_mode != "unspecified" else (state.get("work_mode") or "unspecified"),
        "currency": currency,
        "currency_explicit": bool(extract.currency) or bool(state.get("currency_explicit")),
        "needs_clarification": still_vague,
        "clarifying_questions": questions,
        "assumptions": assumptions,
        "data_warnings": warnings,
    }