"""Adzuna jobs API, exposed as a LangChain tool the model can call."""

from __future__ import annotations

import time
from typing import Any

import httpx
from langchain_core.tools import tool

from talent_scout.config import get_settings

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"
MAX_PER_PAGE = 50

COUNTRY_HINTS: list[tuple[str, str]] = [
    ("bengaluru", "in"),
    ("bangalore", "in"),
    ("hyderabad", "in"),
    ("mumbai", "in"),
    ("pune", "in"),
    ("chennai", "in"),
    ("delhi", "in"),
    ("gurgaon", "in"),
    ("gurugram", "in"),
    ("noida", "in"),
    ("kolkata", "in"),
    ("india", "in"),
    ("austin", "us"),
    ("texas", "us"),
    ("california", "us"),
    ("new york", "us"),
    ("seattle", "us"),
    ("chicago", "us"),
    ("united states", "us"),
    ("usa", "us"),
    ("u.s.", "us"),
    ("london", "gb"),
    ("manchester", "gb"),
    ("united kingdom", "gb"),
    ("england", "gb"),
    ("uk", "gb"),
    ("sydney", "au"),
    ("melbourne", "au"),
    ("australia", "au"),
    ("toronto", "ca"),
    ("vancouver", "ca"),
    ("canada", "ca"),
    ("singapore", "sg"),
    ("berlin", "de"),
    ("germany", "de"),
    ("paris", "fr"),
    ("france", "fr"),
    ("amsterdam", "nl"),
]


def infer_country(location: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit.lower()
    text = (location or "").lower()
    for hint, code in COUNTRY_HINTS:
        if hint in text:
            return code
    return "us"


def _request_with_retry(url: str, params: dict[str, Any], *, attempts: int = 3) -> dict[str, Any]:
    last_error: Exception | None = None
    for i in range(attempts):
        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.get(url, params=params)
            if response.status_code == 429:
                time.sleep(1.5 * (i + 1))
                last_error = RuntimeError("Adzuna rate limit (429)")
                continue
            if response.status_code >= 500:
                time.sleep(1.0 * (i + 1))
                last_error = RuntimeError(f"Adzuna server error {response.status_code}")
                continue
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException as exc:
            last_error = exc
            time.sleep(1.0 * (i + 1))
        except httpx.HTTPError as exc:
            last_error = exc
            time.sleep(0.5 * (i + 1))
    raise RuntimeError(f"Adzuna request failed after {attempts} attempts: {last_error}")


def fetch_adzuna_page(
    *,
    query: str,
    location: str,
    country: str,
    page: int = 1,
    results_per_page: int = 50,
    days: int = 30,
) -> dict[str, Any]:
    settings = get_settings()
    if not settings.has_adzuna():
        raise RuntimeError(
            "Adzuna credentials missing. Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env"
        )
    page = max(1, page)
    results_per_page = min(max(1, results_per_page), MAX_PER_PAGE)
    url = f"{ADZUNA_BASE}/{country}/search/{page}"
    params = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": query,
        "where": location,
        "results_per_page": results_per_page,
        "max_days_old": days,
        "content-type": "application/json",
    }
    data = _request_with_retry(url, params)
    results = []
    for raw in data.get("results") or []:
        results.append(_normalize(raw, source_query=query))
    return {
        "count_reported": data.get("count"),
        "page": page,
        "returned": len(results),
        "results": results,
    }


def _normalize(raw: dict[str, Any], *, source_query: str) -> dict[str, Any]:
    company = ""
    if isinstance(raw.get("company"), dict):
        company = raw["company"].get("display_name") or ""
    loc = ""
    if isinstance(raw.get("location"), dict):
        loc = raw["location"].get("display_name") or ""
    description = raw.get("description") or ""
    if len(description) > 1200:
        description = description[:1200] + "…"
    return {
        "id": str(raw.get("id") or raw.get("adref") or ""),
        "title": raw.get("title") or "",
        "company": company,
        "location": loc,
        "created": raw.get("created"),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": bool(raw.get("salary_is_predicted")),
        "description": description,
        "url": raw.get("redirect_url") or "",
        "source_query": source_query,
    }


@tool
def search_jobs(
    query: str,
    location: str,
    country: str = "us",
    page: int = 1,
    results_per_page: int = 50,
    days: int = 30,
) -> dict[str, Any]:
    """Search live job postings on Adzuna.

    Use a short query (job title / key skills). `country` is an Adzuna
    country code such as in, us, gb. `days` is max listing age.
    """
    return fetch_adzuna_page(
        query=query,
        location=location,
        country=country.lower(),
        page=page,
        results_per_page=results_per_page,
        days=days,
    )
