"""Step 1 — parse the hiring request into typed state and decide if we must pause."""

from __future__ import annotations

from typing import Any

from langgraph.store.base import BaseStore

from talent_scout.llm_utils import structured_invoke
from talent_scout.prompts import INTAKE_SYSTEM
from talent_scout.salary import COUNTRY_CURRENCY
from talent_scout.schemas import IntakeExtract
from talent_scout.state import AgentState
from talent_scout.tools.adzuna import infer_country


PREF_NAMESPACE = lambda user_id: ("prefs", user_id)  # noqa: E731


def _load_currency_preference(store: BaseStore | None, user_id: str) -> str | None:
    if store is None:
        return None
    item = store.get(PREF_NAMESPACE(user_id), "preferences")
    if item and isinstance(item.value, dict):
        return item.value.get("currency")
    return None


def intake(state: AgentState, *, store: BaseStore | None = None) -> dict[str, Any]:
    user_id = state.get("user_id") or "default"
    remembered = _load_currency_preference(store, user_id)

    extract = structured_invoke(
        IntakeExtract,
        system=INTAKE_SYSTEM,
        user=f"Hiring request:\n{state.get('raw_request', '')}",
    )

    assumptions: list[str] = []
    role = (extract.role or "").strip()
    location = (extract.location or "").strip()

    country = infer_country(location)
    currency = extract.currency or remembered or COUNTRY_CURRENCY.get(country, "USD")
    if extract.currency is None and remembered:
        assumptions.append(
            f"Used remembered currency preference {remembered} for this user."
        )
    elif extract.currency is None:
        assumptions.append(
            f"Assumed reporting currency {currency} from inferred country '{country}'."
        )

    needs = bool(extract.is_ambiguous) or not role or not location
    questions = list(extract.clarifying_questions)[:3]
    if needs and not questions:
        if not role:
            questions.append("What is the specific role / job family you want to hire?")
        if not location:
            questions.append("Which city or region should we research?")
        if role and location:
            questions.append(
                "Can you narrow the role (domain, seniority) or the location (city vs region)?"
            )
        questions = questions[:3]

    return {
        "role": role,
        "location": location,
        "seniority": extract.seniority or "",
        "work_mode": extract.work_mode,
        "currency": currency,
        "needs_clarification": needs,
        "clarifying_questions": questions,
        "clarify_rounds": state.get("clarify_rounds") or 0,
        "fetch_retries": 0,
        "batch_analyses": [],
        "assumptions": assumptions,
        "data_warnings": [],
        "user_id": user_id,
    }
