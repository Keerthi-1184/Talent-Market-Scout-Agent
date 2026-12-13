"""Pydantic models for intake, search plans, analysis, and the final brief.

Structured output is produced by binding these models to the LLM
(`with_structured_output`), not by parsing free text.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
Confidence = Literal["High", "Medium", "Low"]
WorkMode = Literal["remote", "hybrid", "on-site", "unspecified"]


# ------------------------------------------------------------ intake ------
class IntakeExtract(BaseModel):
    """What the intake node extracts from the user's hiring request."""

    role: str | None = Field(None, description="Job family / title if identifiable")
    location: str | None = Field(None, description="City, region, or country")
    seniority: str | None = Field(None, description="e.g. junior, mid, senior, staff, lead")
    work_mode: WorkMode = "unspecified"
    currency: str | None = Field(
        None, description="ISO currency code ONLY if the user explicitly asked for one, else null"
    )
    is_ambiguous: bool = Field(
        ..., description="True if role, location, or scope is too vague to search well"
    )
    ambiguity_reasons: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="1-3 targeted questions. Empty if the request is already clear.",
        max_length=3,
    )


# --------------------------------------------------------------- plan -----
class SearchPlan(BaseModel):
    """How we will query the jobs API."""

    title_variants: list[str] = Field(
        ..., min_length=1, max_length=6, description="Query strings, most specific first"
    )
    location: str
    country_code: str = Field(..., description="Adzuna country code, e.g. in, us, gb")
    days_back: int = Field(30, ge=1, le=365)
    target_postings: int = Field(100, ge=10, le=300)
    distance_km: int | None = Field(None, ge=1, le=300, description="Search radius, e.g. 25 for a city")
    min_relevant: int = Field(
        30, ge=5, le=100, description="Relevant postings needed before we stop broadening"
    )
    broader_location: str | None = Field(
        None, description="Wider region to use on retry 2, e.g. Karnataka for Bangalore"
    )
    broaden_notes: str = ""

    @field_validator("title_variants")
    @classmethod
    def _clean_titles(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for t in v:
            t = (t or "").strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        if not out:
            raise ValueError("title_variants needs at least one non-empty title")
        return out[:6]

    @field_validator("country_code")
    @classmethod
    def _lower_cc(cls, v: str) -> str:
        return (v or "").strip().lower()


class JobPosting(BaseModel):
    id: str
    title: str
    company: str
    location: str
    created: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    description: str = ""
    url: str = ""
    source_query: str = ""


# ----------------------------------------------- LLM: per-posting tags ----
class PostingTag(BaseModel):
    """One posting's LLM tags. Counting happens in code (analytics.compute_stats)."""

    id: str
    relevant: bool = Field(..., description="True only if the posting is for the target occupation")
    skills: list[str] = Field(default_factory=list, max_length=15)


class BatchAnalysis(BaseModel):
    postings: list[PostingTag]


# ------------------------------------------------------ LLM: brief draft --
class InsightDraft(BaseModel):
    fact_id: str = Field(..., description="ID of the computed fact (e.g. F1) this is based on")
    finding: str = Field(..., description="1-2 sentences. Use only numbers from that fact.")


class BriefDraft(BaseModel):
    summary: str = Field(..., description="2-3 sentences on this market")
    insights: list[InsightDraft] = Field(default_factory=list, max_length=8)
    suggested_job_title: str
    top_skills_for_jd: list[str] = Field(..., min_length=1, max_length=10)
    jd_advice: str = ""
    outlook: Outlook
    outlook_reason: str = Field(..., description="One line")


# ------------------------------------------------------- final brief ------
class Insight(BaseModel):
    finding: str
    confidence: Confidence
    n_postings: int = Field(..., ge=0)
    why_this_confidence: str
    dimension: str = ""
    fact_id: str = ""


class Recommendations(BaseModel):
    suggested_job_title: str
    salary_band: str
    top_skills_for_jd: list[str]
    jd_advice: str = ""


class HiringOutlook(BaseModel):
    label: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: str = ""
    postings_fetched: int = 0
    postings_analysed: int = 0
    fetch_retries_used: int = 0
    queries_run: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    data_warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured brief — JSON schema of the agent output."""

    role: str
    location: str
    summary: str = Field(..., description="2-3 sentences on this market")
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    low_data_warning: str | None = None
    run_notes: RunNotes