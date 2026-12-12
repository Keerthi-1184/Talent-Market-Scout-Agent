"""Pydantic models for intake, search plans, analysis, and the final brief.

Structured output is produced by binding these models to the LLM
(`with_structured_output`), not by parsing free text.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
Confidence = Literal["High", "Medium", "Low"]
WorkMode = Literal["remote", "hybrid", "on-site", "unspecified"]


class IntakeExtract(BaseModel):
    """What the intake node extracts from the user's hiring request."""

    role: str | None = Field(None, description="Job family / title if identifiable")
    location: str | None = Field(None, description="City, region, or country")
    seniority: str | None = Field(
        None, description="e.g. junior, mid, senior, staff, lead"
    )
    work_mode: WorkMode = "unspecified"
    currency: str | None = Field(
        None, description="ISO currency code if the user mentioned pay, else null"
    )
    is_ambiguous: bool = Field(
        ...,
        description="True if role, location, or scope is too vague to search well",
    )
    ambiguity_reasons: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="1–3 targeted questions. Empty if the request is already clear.",
        max_length=3,
    )


class SearchPlan(BaseModel):
    """How we will query the jobs API."""

    title_variants: list[str] = Field(
        ..., description="Query strings to try, most specific first"
    )
    location: str
    country_code: str = Field(..., description="Adzuna country code, e.g. in, us, gb")
    days_back: int = Field(30, ge=1, le=365)
    target_postings: int = Field(50, ge=10, le=200)
    broaden_notes: str = ""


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


class SkillMention(BaseModel):
    canonical: str = Field(..., description="Normalized skill name, e.g. PostgreSQL")
    variants_seen: list[str] = Field(default_factory=list)
    posting_count: int = Field(..., ge=0)


class EmployerMention(BaseModel):
    name: str
    posting_count: int = Field(..., ge=0)


class BatchAnalysis(BaseModel):
    """LLM extraction for one batch of postings. Counts are later merged in code."""

    batch_index: int
    posting_count: int
    skills: list[SkillMention] = Field(default_factory=list)
    employers: list[EmployerMention] = Field(default_factory=list)
    qualitative_notes: str = ""


class SalaryStats(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    n_with_salary: int
    share_disclosing_pay: float = Field(..., ge=0, le=1)
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    notes: str = ""


class DemandStats(BaseModel):
    n_postings: int
    n_unique_employers: int
    newest_created: str | None = None
    oldest_created: str | None = None
    top_employers: list[EmployerMention] = Field(default_factory=list)


class MergedAnalysis(BaseModel):
    demand: DemandStats
    compensation: SalaryStats
    skills: list[SkillMention] = Field(default_factory=list)
    qualitative_notes: list[str] = Field(default_factory=list)


class Insight(BaseModel):
    finding: str
    confidence: Confidence
    n_postings: int = Field(..., ge=0)
    why_this_confidence: str


class Recommendations(BaseModel):
    suggested_job_title: str
    salary_band: str
    top_skills_for_jd: list[str]


class HiringOutlook(BaseModel):
    label: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: str = ""
    postings_analysed: int = 0
    fetch_retries_used: int = 0
    assumptions: list[str] = Field(default_factory=list)
    data_warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured brief — JSON schema of the agent output."""

    role: str
    location: str
    summary: str = Field(..., description="2–3 sentences on this market")
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
