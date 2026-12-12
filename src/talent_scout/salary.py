"""Deterministic compensation math. The LLM never computes percentiles."""

from __future__ import annotations

from talent_scout.schemas import JobPosting, SalaryStats

COUNTRY_CURRENCY = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "au": "AUD",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "at": "EUR",
    "sg": "SGD",
    "za": "ZAR",
    "br": "BRL",
    "nz": "NZD",
    "pl": "PLN",
}


def annualise(amount: float, period_hint: str | None) -> float:
    """Adzuna usually returns annual figures; guard hourly/monthly leftovers."""
    if not period_hint:
        # Heuristic: very small numbers in USD-like markets are likely hourly.
        if amount < 200:
            return amount * 2080
        if amount < 5000:
            return amount * 12
        return amount
    p = period_hint.lower()
    if "hour" in p:
        return amount * 2080
    if "day" in p:
        return amount * 260
    if "month" in p:
        return amount * 12
    return amount


def _midpoint(posting: JobPosting) -> float | None:
    lo, hi = posting.salary_min, posting.salary_max
    if lo is None and hi is None:
        return None
    if lo is None:
        return float(hi)  # type: ignore[arg-type]
    if hi is None:
        return float(lo)
    return (float(lo) + float(hi)) / 2.0


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        raise ValueError("empty")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def compute_salary_stats(
    postings: list[JobPosting],
    *,
    currency: str,
) -> SalaryStats:
    values: list[float] = []
    n_predicted = 0
    for posting in postings:
        if posting.salary_is_predicted:
            n_predicted += 1
            continue
        mid = _midpoint(posting)
        if mid is None or mid <= 0:
            continue
        annual = annualise(mid, None)
        values.append(annual)

    n = len(postings)
    n_pay = len(values)
    share = (n_pay / n) if n else 0.0
    values.sort()
    notes = []
    if n_predicted:
        notes.append(f"Excluded {n_predicted} Adzuna-predicted salaries from the band.")
    if n_pay == 0:
        notes.append("No usable salary figures in the fetched postings.")
    elif share < 0.2:
        notes.append(
            f"Only {n_pay}/{n} postings disclosed pay; band is directional."
        )

    return SalaryStats(
        currency=currency,
        n_with_salary=n_pay,
        share_disclosing_pay=round(share, 3),
        median=round(percentile(values, 0.5), 0) if values else None,
        p25=round(percentile(values, 0.25), 0) if values else None,
        p75=round(percentile(values, 0.75), 0) if values else None,
        notes=" ".join(notes),
    )


def format_money(amount: float | None, currency: str) -> str:
    if amount is None:
        return "n/a"
    if currency == "INR":
        return f"₹{amount:,.0f}"
    if currency == "GBP":
        return f"£{amount:,.0f}"
    if currency == "EUR":
        return f"€{amount:,.0f}"
    return f"{currency} {amount:,.0f}"
