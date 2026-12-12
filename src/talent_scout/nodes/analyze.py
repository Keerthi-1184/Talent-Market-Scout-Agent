"""Step 4 — batch LLM analysis (LangGraph Send) plus deterministic merge."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from langgraph.types import Send

from talent_scout.llm_utils import structured_invoke
from talent_scout.prompts import BATCH_ANALYSIS_SYSTEM
from talent_scout.salary import COUNTRY_CURRENCY, compute_salary_stats
from talent_scout.schemas import (
    BatchAnalysis,
    DemandStats,
    EmployerMention,
    JobPosting,
    MergedAnalysis,
    SkillMention,
)
from talent_scout.state import AgentState
from talent_scout.tools.adzuna import infer_country

BATCH_SIZE = 40  # keep each LLM call well inside the context window
EMPTY_BATCH_ROUTE = "merge_analysis"


def _as_postings(raw: list[Any]) -> list[JobPosting]:
    out: list[JobPosting] = []
    for item in raw or []:
        if isinstance(item, JobPosting):
            out.append(item)
        else:
            out.append(JobPosting.model_validate(item))
    return out


def chunk_postings(postings: list[JobPosting], size: int = BATCH_SIZE) -> list[list[JobPosting]]:
    if not postings:
        return []
    return [postings[i : i + size] for i in range(0, len(postings), size)]


def fanout_or_merge(state: AgentState) -> list[Send] | str:
    postings = _as_postings(state.get("postings") or [])
    batches = chunk_postings(postings)
    if not batches:
        return EMPTY_BATCH_ROUTE
    sends: list[Send] = []
    for i, batch in enumerate(batches):
        sends.append(
            Send(
                "analyze_batch",
                {
                    "batch_index": i,
                    "postings": [p.model_dump() for p in batch],
                    "role": state.get("role"),
                    "location": state.get("location"),
                },
            )
        )
    return sends


def analyze_batch(state: dict[str, Any]) -> dict[str, Any]:
    batch_index = int(state.get("batch_index") or 0)
    postings = _as_postings(state.get("postings") or [])
    compact = []
    for p in postings:
        compact.append(
            {
                "title": p.title,
                "company": p.company,
                "location": p.location,
                "created": p.created,
                "description": p.description[:800],
            }
        )
    user = (
        f"Role being researched: {state.get('role')} in {state.get('location')}\n"
        f"Batch {batch_index}, {len(compact)} postings:\n"
        f"{json.dumps(compact, indent=2)}"
    )
    try:
        analysis = structured_invoke(
            BatchAnalysis,
            system=BATCH_ANALYSIS_SYSTEM,
            user=user,
        )
        analysis.batch_index = batch_index
        analysis.posting_count = len(postings)
        payload = analysis.model_dump()
    except Exception as exc:  # noqa: BLE001
        payload = BatchAnalysis(
            batch_index=batch_index,
            posting_count=len(postings),
            skills=[],
            employers=[],
            qualitative_notes=f"Batch analysis failed: {exc}",
        ).model_dump()
    return {"batch_analyses": [payload]}


def _merge_skills(batches: list[BatchAnalysis]) -> list[SkillMention]:
    counts: dict[str, int] = defaultdict(int)
    variants: dict[str, set[str]] = defaultdict(set)
    for batch in batches:
        for skill in batch.skills:
            key = skill.canonical.strip()
            if not key:
                continue
            canon = key
            # Light merge of common casings
            existing = next((k for k in counts if k.lower() == canon.lower()), None)
            if existing:
                canon = existing
            counts[canon] += int(skill.posting_count)
            for v in skill.variants_seen or [skill.canonical]:
                variants[canon].add(v)
    merged = [
        SkillMention(
            canonical=name,
            variants_seen=sorted(variants[name]),
            posting_count=count,
        )
        for name, count in counts.items()
    ]
    merged.sort(key=lambda s: (-s.posting_count, s.canonical.lower()))
    return merged[:25]


def _merge_employers(postings: list[JobPosting]) -> list[EmployerMention]:
    counts: dict[str, int] = defaultdict(int)
    for p in postings:
        name = (p.company or "").strip()
        if not name or name.lower() in {"confidential", "undisclosed", "n/a", "unknown"}:
            continue
        counts[name] += 1
    items = [EmployerMention(name=n, posting_count=c) for n, c in counts.items()]
    items.sort(key=lambda e: (-e.posting_count, e.name.lower()))
    return items


def merge_analysis(state: AgentState) -> dict[str, Any]:
    postings = _as_postings(state.get("postings") or [])
    raw_batches = state.get("batch_analyses") or []
    batches: list[BatchAnalysis] = []
    for item in raw_batches:
        if isinstance(item, BatchAnalysis):
            batches.append(item)
        else:
            batches.append(BatchAnalysis.model_validate(item))

    employers = _merge_employers(postings)
    created = [p.created for p in postings if p.created]
    created_sorted = sorted(created)
    country = infer_country(state.get("location") or "")
    currency = state.get("currency") or COUNTRY_CURRENCY.get(country, "USD")
    salary = compute_salary_stats(postings, currency=currency)

    demand = DemandStats(
        n_postings=len(postings),
        n_unique_employers=len(employers),
        newest_created=created_sorted[-1] if created_sorted else None,
        oldest_created=created_sorted[0] if created_sorted else None,
        top_employers=employers[:10],
    )
    notes = [b.qualitative_notes for b in batches if b.qualitative_notes]
    merged = MergedAnalysis(
        demand=demand,
        compensation=salary,
        skills=_merge_skills(batches),
        qualitative_notes=notes,
    )
    warnings = []
    if len(postings) < 15:
        warnings.append(
            f"Only {len(postings)} postings analysed after broadening; insights are directional."
        )
    if salary.n_with_salary == 0:
        warnings.append("Salary band cannot be evidenced from this fetch.")
    return {"merged_analysis": merged.model_dump(), "data_warnings": warnings}
