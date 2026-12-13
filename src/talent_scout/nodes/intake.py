"""Step 1 — parse the hiring request into typed state and decide if we must pause."""

from __future__ import annotations

from typing import Any

from langgraph.store.base import BaseStore

from talent_scout.llm_utils import StructuredOutputError, structured_invoke
from talent_scout.prompts import INTAKE_SYSTEM
from talent_scout.schemas import IntakeExtract
from talent_scout.state import AgentState
from talent_scout.tools.adzuna import infer_country

PREF_NAMESPACE = lambda user_id: ("prefs", user_id)  # noqa: E731

GENERIC_ROLES = {
    "engineer", "developer", "manager", "analyst", "consultant", "designer",
    "scientist", "specialist", "executive", "officer", "associate", "technician",
}
# Used only by the rule-based fallback when the LLM is unavailable.
US_STATES = {
    "texas", "california", "florida", "new york", "washington", "illinois",
    "georgia", "ohio", "arizona", "colorado", "virginia", "massachusetts",
}


def _load_preferences(store: BaseStore | None, user_id: str) -> dict[str, Any]:
    if store is None:
        return {}
    item = store.get(PREF_NAMESPACE(user_id), "preferences")
    return dict(item.value) if item and isinstance(item.value, dict) else {}


def _rule_based_extract(raw: str) -> IntakeExtract:
    """Fallback used only if the LLM fails: split 'role, location' and ask safe questions."""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    role = parts[0] if parts else ""
    location = parts[1] if len(parts) > 1 else ""
    words = set(role.lower().split())
    generic = bool(words) and words <= GENERIC_ROLES
    state_level = location.lower() in US_STATES
    return IntakeExtract(
        role=role or None,
        location=location or None,
        is_ambiguous=generic or state_level or not role or not location,
        ambiguity_reasons=["rule-based check (LLM unavailable)"],
    )


def intake(state: AgentState, *, store: BaseStore) -> dict[str, Any]:
    user_id = state.get("user_id") or "default"
    prefs = _load_preferences(store, user_id)
    warnings: list[str] = []
    assumptions: list[str] = []

    try:
        extract = structured_invoke(
            IntakeExtract,
            system=INTAKE_SYSTEM,
            user=f"Hiring request:\n{state.get('raw_request', '')}",
        )
    except StructuredOutputError as exc:
        warnings.append(f"intake: LLM failed ({exc}); used rule-based parsing")
        extract = _rule_based_extract(state.get("raw_request", ""))

    role = (extract.role or "").strip()
    location = (extract.location or "").strip()
    country = infer_country(location)

    # Currency: only what the user said, or a saved preference. The market default
    # is applied later (merge_analysis) once the final country is known.
    currency = (extract.currency or "").strip().upper()
    explicit = bool(currency)
    if not currency and prefs.get("currency"):
        currency = prefs["currency"]
        assumptions.append(f"Used remembered currency preference {currency} for this user.")

    needs = bool(extract.is_ambiguous) or not role or not location
    questions = list(extract.clarifying_questions)[:3]
    # Guard against over-asking: a specific role in a place we can resolve is a clear request
    # (the assessment's own example, "Data Analyst, Bangalore", must go straight through).
    specific_role = bool(role) and not set(role.lower().split()) <= GENERIC_ROLES
    specific_place = bool(location) and country is not None and location.lower() not in US_STATES
    if needs and extract.is_ambiguous and specific_role and specific_place:
        needs, questions = False, []
        assumptions.append(
            f"Treated '{role}' in '{location}' as specific enough; optional questions were skipped."
        )
    if location and country is None and not needs:
        needs = True
        questions.append(f"Which country is '{location}' in?")
    if needs and not questions:
        if not role:
            questions.append("What is the specific role / job family you want to hire?")
        elif set(role.lower().split()) <= GENERIC_ROLES:
            questions.append(f"Which kind of {role} do you mean (e.g. software, mechanical, civil)?")
        if not location:
            questions.append("Which city or region should we research?")
        elif location.lower() in US_STATES:
            questions.append(f"Should we search all of {location.title()} or one city?")
        if not questions:
            questions.append("Can you narrow the role (domain, seniority) or the location (city vs region)?")
    questions = questions[:3]

    return {
        "role": role,
        "location": location,
        "country": country or "",
        "seniority": extract.seniority or "",
        "work_mode": extract.work_mode,
        "currency": currency,
        "currency_explicit": explicit,
        "needs_clarification": needs,
        "clarifying_questions": questions,
        "clarify_rounds": state.get("clarify_rounds") or 0,
        "fetch_retries": 0,
        "assumptions": assumptions,
        "data_warnings": warnings,
        "user_id": user_id,
    }