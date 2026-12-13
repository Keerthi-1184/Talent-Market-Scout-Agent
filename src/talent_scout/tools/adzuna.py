"""Adzuna jobs API, exposed as a LangChain tool the model can call."""

from __future__ import annotations

import re
import time
from typing import Any

import httpx
from langchain_core.tools import tool

from talent_scout.config import get_settings

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"
MAX_PER_PAGE = 50

ADZUNA_COUNTRIES = {
    "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es",
    "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
}

COUNTRY_HINTS: list[tuple[str, str]] = [
    ("bengaluru", "in"), ("bangalore", "in"), ("hyderabad", "in"), ("mumbai", "in"),
    ("pune", "in"), ("chennai", "in"), ("delhi", "in"), ("gurgaon", "in"),
    ("gurugram", "in"), ("noida", "in"), ("kolkata", "in"), ("india", "in"),
    ("austin", "us"), ("dallas", "us"), ("houston", "us"), ("texas", "us"),
    ("california", "us"), ("new york", "us"), ("seattle", "us"), ("chicago", "us"),
    ("san francisco", "us"), ("united states", "us"), ("usa", "us"), ("u.s.", "us"),
    ("london", "gb"), ("manchester", "gb"), ("united kingdom", "gb"), ("england", "gb"),
    ("uk", "gb"), ("sydney", "au"), ("melbourne", "au"), ("australia", "au"),
    ("toronto", "ca"), ("vancouver", "ca"), ("canada", "ca"), ("singapore", "sg"),
    ("berlin", "de"), ("germany", "de"), ("paris", "fr"), ("france", "fr"),
    ("amsterdam", "nl"), ("netherlands", "nl"), ("madrid", "es"), ("spain", "es"),
    ("milan", "it"), ("italy", "it"), ("warsaw", "pl"), ("poland", "pl"),
    ("zurich", "ch"), ("switzerland", "ch"), ("auckland", "nz"), ("new zealand", "nz"),
    ("johannesburg", "za"), ("cape town", "za"), ("south africa", "za"),
    ("sao paulo", "br"), ("brazil", "br"), ("mexico", "mx"),
]


# A whole country is not a place Adzuna can match in `where`; passing it can return almost nothing.
COUNTRY_LEVEL = {
    "united states", "usa", "us", "u.s.", "united kingdom", "uk", "england", "india", "canada",
    "australia", "germany", "france", "singapore", "netherlands", "spain", "italy", "poland",
    "switzerland", "new zealand", "south africa", "brazil", "mexico", "austria", "belgium",
}


def _is_country_level(location: str) -> bool:
    return (location or "").strip().lower() in COUNTRY_LEVEL


class PermanentAPIError(RuntimeError):
    """4xx other than 429: retrying will not help."""


def infer_country(location: str, explicit: str | None = None) -> str | None:
    """Return an Adzuna country code, or None if it cannot be determined.

    Never silently defaults: callers decide whether to ask the user or assume.
    """
    if explicit and explicit.strip().lower() in ADZUNA_COUNTRIES:
        return explicit.strip().lower()
    text = (location or "").lower()
    for hint, code in COUNTRY_HINTS:
        if re.search(rf"(?<![a-z]){re.escape(hint)}(?![a-z])", text):
            return code
    return None


def _request_with_retry(url: str, params: dict[str, Any], *, attempts: int = 3) -> dict[str, Any]:
    """GET with backoff on timeouts, network errors, 429 and 5xx. 4xx fails fast."""
    last_error: Exception | None = None
    for i in range(attempts):
        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.get(url, params=params)
            if response.status_code == 429:
                last_error = RuntimeError("Adzuna rate limit (429)")
                time.sleep(min(2 ** (i + 1), 10))
                continue
            if response.status_code >= 500:
                last_error = RuntimeError(f"Adzuna server error {response.status_code}")
                time.sleep(1.0 * (i + 1))
                continue
            if response.status_code >= 400:
                raise PermanentAPIError(f"Adzuna HTTP {response.status_code}: {response.text[:150]}")
            return response.json()
        except PermanentAPIError:
            raise
        except httpx.TimeoutException as exc:
            last_error = exc
            time.sleep(1.0 * (i + 1))
        except httpx.HTTPError as exc:
            last_error = exc
            time.sleep(0.5 * (i + 1))
        except ValueError as exc:  # non-JSON body
            raise PermanentAPIError("Adzuna returned non-JSON content") from exc
    raise RuntimeError(f"Adzuna request failed after {attempts} attempts: {last_error}")


def _is_predicted(value: Any) -> bool:
    """Adzuna sends salary_is_predicted as the STRING "0" or "1"; bool("0") would be True."""
    return str(value).strip().lower() in {"1", "true", "yes"}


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
        "salary_is_predicted": _is_predicted(raw.get("salary_is_predicted", "0")),
        "description": description,
        "url": raw.get("redirect_url") or "",
        "source_query": source_query,
    }


def fetch_adzuna_page(
    *,
    query: str,
    location: str,
    country: str,
    page: int = 1,
    results_per_page: int = 50,
    days: int = 30,
    distance_km: int | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    if not settings.has_adzuna():
        raise RuntimeError("Adzuna credentials missing. Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env")
    country = (country or "").lower()
    if country not in ADZUNA_COUNTRIES:
        raise RuntimeError(f"Unsupported Adzuna country '{country}'. Use one of {sorted(ADZUNA_COUNTRIES)}.")
    page = max(1, int(page))
    results_per_page = min(max(1, int(results_per_page)), MAX_PER_PAGE)
    url = f"{ADZUNA_BASE}/{country}/search/{page}"
    params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": query,
        "results_per_page": results_per_page,
        "max_days_old": max(1, min(int(days), 365)),
        "content-type": "application/json",
    }
    if location and not _is_country_level(location):
        params["where"] = location
        if distance_km:
            params["distance"] = int(distance_km)
    data = _request_with_retry(url, params)
    results = [_normalize(raw, source_query=query) for raw in data.get("results") or [] if raw.get("title")]
    return {
        "count_reported": data.get("count"),
        "page": page,
        "returned": len(results),
        "results": results,
    }


@tool
def search_jobs(
    query: str,
    location: str,
    country: str = "us",
    page: int = 1,
    results_per_page: int = 50,
    days: int = 30,
    distance_km: int | None = None,
) -> dict[str, Any]:
    """Search live job postings on Adzuna.

    Use ONE short job title per call (e.g. 'data analyst'); call again for other title
    variants or pages. `country` is an Adzuna market code: gb us at au be br ca ch de es fr
    in it mx nl nz pl sg za. `days` is the max listing age. `distance_km` is an optional radius.
    """
    return fetch_adzuna_page(
        query=query,
        location=location,
        country=country.lower(),
        page=page,
        results_per_page=results_per_page,
        days=days,
        distance_km=distance_km,
    )