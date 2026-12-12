"""Streamlit UI: HITL pauses plus a structured market brief (Markdown + JSON)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from talent_scout.config import get_settings
from talent_scout.graph import build_graph
from talent_scout.runtime import (
    config_for,
    new_thread_id,
    pending_interrupt,
    resume_run,
    start_run,
)

st.set_page_config(page_title="Talent Market Scout", page_icon="◎", layout="wide")

CONFIDENCE_STYLE = {
    "High": ("#065f46", "#d1fae5"),
    "Medium": ("#92400e", "#fef3c7"),
    "Low": ("#9f1239", "#ffe4e6"),
}
OUTLOOK_STYLE = {
    "Favourable": ("#065f46", "#d1fae5"),
    "Competitive": ("#9a3412", "#ffedd5"),
    "Hard to fill": ("#9f1239", "#ffe4e6"),
}

st.markdown(
    """
    <style>
      .block-container { max-width: 1280px; padding-top: 1.4rem; }
      .eyebrow { letter-spacing: .08em; text-transform: uppercase; font-size: .72rem; color: #64748b; margin-bottom: 0; }
      .badge { display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
      .insight-card { border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; background: #fff; }
      .section-card { border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px; margin-bottom: 14px; background: #f8fafc; }
      .outlook-banner { border-radius: 12px; padding: 16px 18px; margin: 8px 0 16px 0; }
      .muted { color: #64748b; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_app():
    """Compile once so MemorySaver survives Streamlit reruns."""
    return build_graph()


def init_session() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = new_thread_id()
    if "user_id" not in st.session_state:
        st.session_state.user_id = "csm-demo"
    if "phase" not in st.session_state:
        st.session_state.phase = "idle"
    if "error" not in st.session_state:
        st.session_state.error = ""
    if "last_brief" not in st.session_state:
        st.session_state.last_brief = None
    if "last_markdown" not in st.session_state:
        st.session_state.last_markdown = ""


def compiled():
    return get_app()


def current_interrupt():
    return pending_interrupt(
        st.session_state.thread_id,
        st.session_state.user_id,
        compiled=compiled(),
    )


def current_values() -> dict:
    snap = compiled().get_state(
        config_for(st.session_state.thread_id, st.session_state.user_id)
    )
    return dict(snap.values) if snap else {}


def cache_brief_from_values(values: dict) -> None:
    if values.get("brief"):
        st.session_state.last_brief = values["brief"]
    if values.get("brief_markdown"):
        st.session_state.last_markdown = values["brief_markdown"]


def run_start(request: str, skip_plan: bool) -> None:
    st.session_state.error = ""
    st.session_state.last_brief = None
    st.session_state.last_markdown = ""
    try:
        with st.spinner("Scouting the market — intake, fetch, analyse, write brief…"):
            start_run(
                request,
                thread_id=st.session_state.thread_id,
                user_id=st.session_state.user_id,
                skip_plan_approval=skip_plan,
                compiled=compiled(),
            )
        st.session_state.phase = "running"
        cache_brief_from_values(current_values())
    except Exception as exc:  # noqa: BLE001
        st.session_state.error = str(exc)
        st.session_state.phase = "error"


def run_resume(value) -> None:
    st.session_state.error = ""
    try:
        with st.spinner("Resuming the graph…"):
            resume_run(
                value,
                thread_id=st.session_state.thread_id,
                user_id=st.session_state.user_id,
                compiled=compiled(),
            )
        cache_brief_from_values(current_values())
    except Exception as exc:  # noqa: BLE001
        st.session_state.error = str(exc)
        st.session_state.phase = "error"


def badge(label: str, fg: str, bg: str) -> str:
    return (
        f'<span class="badge" style="color:{fg};background:{bg};">{label}</span>'
    )


def render_structured_brief(brief: dict, markdown: str) -> None:
    role = brief.get("role") or "Role"
    location = brief.get("location") or "Location"
    outlook = brief.get("hiring_outlook") or {}
    rec = brief.get("recommendations") or {}
    notes = brief.get("run_notes") or {}
    insights = brief.get("insights") or []

    label = outlook.get("label") or "—"
    o_fg, o_bg = OUTLOOK_STYLE.get(label, ("#334155", "#e2e8f0"))

    st.markdown(
        f"### {role}, {location}",
    )
    st.markdown(
        f'<div class="outlook-banner" style="background:{o_bg};color:{o_fg};">'
        f"<strong>Hiring outlook:</strong> {label}"
        f"<div style='margin-top:6px;font-weight:500;color:#1e293b;'>{outlook.get('reason') or ''}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Postings analysed", notes.get("postings_analysed") or 0)
    m2.metric("Broaden retries", notes.get("fetch_retries_used") or 0)
    m3.metric("Insights", len(insights))

    tabs = st.tabs(
        [
            "Readable brief",
            "Markdown",
            "JSON",
            "Confidence & outlook legend",
        ]
    )

    with tabs[0]:
        st.markdown("#### Summary")
        st.write(brief.get("summary") or "—")

        st.markdown("#### Insights")
        st.caption("Each finding has a confidence tag and the number of postings behind it.")
        if not insights:
            st.write("No insights produced.")
        for item in insights:
            conf = item.get("confidence") or "Low"
            fg, bg = CONFIDENCE_STYLE.get(conf, ("#334155", "#e2e8f0"))
            n = item.get("n_postings", 0)
            st.markdown(
                f'<div class="insight-card">'
                f"{badge(conf, fg, bg)} "
                f'<span class="muted">{n} posting{"s" if n != 1 else ""}</span>'
                f'<div style="margin-top:8px;">{item.get("finding") or ""}</div>'
                f'<div class="muted" style="margin-top:6px;">Why this tag: {item.get("why_this_confidence") or ""}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown("#### Recommendations")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f'<div class="section-card"><div class="muted">Suggested job title</div>'
                f"<strong>{rec.get('suggested_job_title') or '—'}</strong></div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="section-card"><div class="muted">Salary band</div>'
                f"<strong>{rec.get('salary_band') or '—'}</strong></div>",
                unsafe_allow_html=True,
            )
        skills = rec.get("top_skills_for_jd") or []
        st.markdown("**Lead the job description with**")
        if skills:
            st.write(" · ".join(skills))
        else:
            st.write("—")

        st.markdown("#### Run notes")
        questions = notes.get("questions_asked") or []
        if questions:
            st.markdown("**Questions asked**")
            for q in questions:
                st.markdown(f"- {q}")
            st.markdown(f"**Answers given:** {notes.get('answers_given') or '—'}")
        else:
            st.markdown("- No clarifying questions (request was clear).")
        st.markdown(f"- Postings analysed: **{notes.get('postings_analysed') or 0}**")
        st.markdown(f"- Broaden retries used: **{notes.get('fetch_retries_used') or 0}**")
        assumptions = notes.get("assumptions") or []
        if assumptions:
            st.markdown("**Assumptions**")
            for a in assumptions:
                st.markdown(f"- {a}")
        warnings = notes.get("data_warnings") or []
        if warnings:
            st.markdown("**Warnings**")
            for w in warnings:
                st.markdown(f"- {w}")

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Markdown",
                data=markdown or "",
                file_name="market_brief.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Download JSON",
                data=json.dumps(brief, indent=2),
                file_name="market_brief.json",
                mime="application/json",
                use_container_width=True,
            )

    with tabs[1]:
        st.markdown(markdown or "_No markdown produced._")
        st.code(markdown or "", language="markdown")

    with tabs[2]:
        st.json(brief)
        st.code(json.dumps(brief, indent=2), language="json")

    with tabs[3]:
        st.markdown("**Confidence tags** (applied to every insight)")
        st.markdown("- **High** — Strong, consistent evidence across many postings (typically n ≥ 30); safe to share.")
        st.markdown("- **Medium** — Partial or mixed evidence, or 10–29 supporting postings; share with a caveat.")
        st.markdown("- **Low** — Thin evidence (n < 10) or almost no salary disclosure; directional only.")
        st.markdown("**Hiring outlook** (exactly one per brief)")
        st.markdown("- **Favourable** — Plenty of talent relative to demand; standard pay is competitive.")
        st.markdown("- **Competitive** — Many employers chasing the same profile; pay and ad quality matter.")
        st.markdown("- **Hard to fill** — Scarce talent or high demand; expect long time-to-hire or premium pay.")


init_session()
settings = get_settings()

st.markdown('<p class="eyebrow">Joveo-style CSM workspace</p>', unsafe_allow_html=True)
st.title("Talent Market Scout")
st.caption(
    "Turns a hiring request into an evidence-backed market brief: volume, pay, skills, and hiring outlook."
)

missing = []
if not settings.has_llm():
    missing.append("OPENAI_API_KEY or GOOGLE_API_KEY")
if not settings.has_adzuna():
    missing.append("ADZUNA_APP_ID and ADZUNA_APP_KEY")
if missing:
    st.warning("Add to `.env`: " + "; ".join(missing))

sidebar, main = st.columns([0.95, 1.55], gap="large")

with sidebar:
    st.subheader("Hiring request")
    request = st.text_area(
        "Role, location, and any extras",
        placeholder="e.g. Data Analyst, Bangalore, hybrid, INR",
        height=110,
        label_visibility="collapsed",
    )
    skip_plan = st.checkbox("Auto-approve search plan", value=True)
    c1, c2 = st.columns(2)
    with c1:
        start = st.button("Scout the market", type="primary", use_container_width=True)
    with c2:
        reset = st.button("New thread", use_container_width=True)

    if reset:
        st.session_state.thread_id = new_thread_id()
        st.session_state.phase = "idle"
        st.session_state.error = ""
        st.session_state.last_brief = None
        st.session_state.last_markdown = ""
        st.rerun()

    if start and request.strip():
        st.session_state.thread_id = new_thread_id()
        run_start(request.strip(), skip_plan)
        st.rerun()

    payload = current_interrupt() if st.session_state.phase != "idle" else None

    if payload and payload.get("type") == "clarify":
        st.subheader("Clarifying questions")
        st.info(payload.get("reason") or "")
        for q in payload.get("questions") or []:
            st.markdown(f"- {q}")
        answers = st.text_area("Your answers", height=120, key="clarify_box")
        if st.button("Resume with answers", type="primary"):
            run_resume({"text": answers})
            st.rerun()

    if payload and payload.get("type") == "approve_plan":
        st.subheader("Search plan")
        st.json(payload.get("plan") or {})
        edits = st.text_area(
            "Optional JSON edits",
            placeholder='{"days_back": 90, "location": "Austin, Texas"}',
            key="plan_edits",
        )
        if st.button("Approve and fetch", type="primary"):
            body: dict | None = {"approved": True}
            if edits.strip():
                try:
                    body["edits"] = json.loads(edits)
                except json.JSONDecodeError:
                    st.error("Edits must be valid JSON.")
                    body = None
            if body is not None:
                run_resume(body)
                st.rerun()

    sample = ROOT / "samples" / "01_clear_data_analyst_bangalore"
    if st.button("Load sample brief (Data Analyst, Bangalore)", use_container_width=True):
        json_path = sample / "brief.json"
        md_path = sample / "brief.md"
        st.session_state.last_brief = json.loads(json_path.read_text(encoding="utf-8"))
        st.session_state.last_markdown = md_path.read_text(encoding="utf-8")
        st.session_state.phase = "sample"
        st.rerun()

    if st.session_state.error:
        st.error(st.session_state.error)

    st.caption(f"thread `{st.session_state.thread_id}`")

with main:
    st.subheader("Market brief")
    values = current_values() if st.session_state.phase not in {"idle", "sample"} else {}
    if values.get("brief"):
        cache_brief_from_values(values)
    payload = current_interrupt() if st.session_state.phase not in {"idle", "sample"} else None

    brief = st.session_state.last_brief
    markdown = st.session_state.last_markdown or (values.get("brief_markdown") or "")

    if payload:
        st.info("Paused for your input on the left. The graph has not moved past this node.")
        if values.get("role") or values.get("location"):
            st.json(
                {
                    "role": values.get("role"),
                    "location": values.get("location"),
                    "postings": len(values.get("postings") or []),
                }
            )
    elif brief:
        render_structured_brief(brief, markdown)
    elif st.session_state.phase == "running":
        st.write("Working through the graph…")
        st.json(
            {
                "role": values.get("role"),
                "location": values.get("location"),
                "postings": len(values.get("postings") or []),
                "fetch_retries": values.get("fetch_retries"),
            }
        )
    else:
        st.markdown(
            """
Submit a hiring request, or load the sample brief to see the output layout:

- **Summary** — 2–3 sentences  
- **Insights** — each with High / Medium / Low and posting count  
- **Recommendations** — title, salary band, JD skills  
- **Hiring outlook** — Favourable, Competitive, or Hard to fill  
- **Run notes** — questions, answers, assumptions  
- **Markdown** and **JSON** tabs for the same brief
            """
        )
