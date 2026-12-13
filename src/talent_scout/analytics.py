"""Deterministic analytics. Every number in the brief is computed here from the
fetched postings, never by the LLM. The LLM only extracts per-posting skills and
writes prose around facts we hand it."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel

# ---- constants (previously in config) -------------------------------------
COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "sg": "SGD",
    "at": "EUR", "be": "EUR", "de": "EUR", "es": "EUR", "fr": "EUR", "it": "EUR",
    "nl": "EUR", "ch": "CHF", "br": "BRL", "mx": "MXN", "nz": "NZD", "pl": "PLN", "za": "ZAR",
}
# Static, APPROXIMATE units per 1 USD; used only when the user asks for a non-local currency.
APPROX_PER_USD = {"USD": 1.0, "INR": 88.0, "GBP": 0.75, "EUR": 0.92, "AUD": 1.5, "CAD": 1.37,
                  "SGD": 1.3, "CHF": 0.88, "BRL": 5.5, "MXN": 18.0, "NZD": 1.65, "PLN": 4.0, "ZAR": 18.0}
CONF_HIGH_N, CONF_MED_N = 40, 15
CONF_SALARY_HIGH_N, CONF_SALARY_MED_N, CONF_SALARY_MAX_SPREAD = 25, 10, 0.6
RELEVANCE_MIN = 0.6

from talent_scout.skills import canonical

# ----------------------------------------------------------- relevance -----
_STOP = {
    "the", "a", "an", "of", "and", "for", "in", "at", "to", "with", "or", "i", "ii", "iii",
    "iv", "sr", "jr", "senior", "junior", "lead", "principal", "staff", "associate",
    "intern", "trainee", "entry", "level", "mid", "head", "chief", "remote", "hybrid",
    "fresher", "graduate", "new", "grad", "contract", "full", "time", "part",
}
_TOK = re.compile(r"[a-z0-9+#]+")


def _norm_tok(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") else t


def title_tokens(title: str) -> set[str]:
    return {_norm_tok(t) for t in _TOK.findall((title or "").lower()) if t not in _STOP}


def relevance_score(title: str, variants: list[str]) -> float:
    """Share of a variant's meaningful tokens present in the posting title (best variant)."""
    t = title_tokens(title)
    best = 0.0
    for v in variants:
        vt = title_tokens(v)
        if vt:
            best = max(best, len(vt & t) / len(vt))
    return best


# ------------------------------------------------------------- dedupe ------
_CO_SUFFIX = re.compile(r"\b(pvt|private|ltd|limited|inc|llc|llp|corp|corporation|co|plc|gmbh|technologies|technology|solutions)\b\.?")


def norm_company(name: str) -> str:
    n = _CO_SUFFIX.sub("", (name or "").lower())
    return re.sub(r"[^a-z0-9]+", " ", n).strip() or "unknown"


def fuzzy_key(p: dict) -> str:
    return "|".join([
        re.sub(r"[^a-z0-9]+", " ", (p.get("title") or "").lower()).strip(),
        norm_company(p.get("company", "")),
        re.sub(r"[^a-z0-9]+", " ", (p.get("location") or "").lower()).strip(),
    ])


def merge_postings(old: Optional[list], new: Optional[list]) -> list:
    """State reducer: append new postings, dropping duplicates by id and by
    (title, company, location) so the same ad re-posted twice counts once."""
    out = list(old or [])
    ids = {str(p.get("id")) for p in out if p.get("id")}
    keys = {fuzzy_key(p) for p in out}
    for p in new or []:
        pid, k = str(p.get("id") or ""), fuzzy_key(p)
        if (pid and pid in ids) or k in keys:
            continue
        out.append(p)
        if pid:
            ids.add(pid)
        keys.add(k)
    return out


# ------------------------------------------------------------- salary ------
def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("empty")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def annualise(p: dict, currency: str) -> tuple[Optional[float], str]:
    """Return (annual_amount, tag). tag explains what we did or why we dropped it.

    - Adzuna's *predicted* salaries are model estimates, not employer-disclosed pay
      -> treated as undisclosed.
    - Values that look hourly or monthly are scaled to annual (heuristic, counted).
    - Implausible values are dropped, never "fixed".
    """
    if str(p.get("salary_is_predicted")) in {"1", "True", "true"} or p.get("salary_is_predicted") is True:
        return None, "predicted"
    lo, hi = p.get("salary_min"), p.get("salary_max")
    vals = [float(v) for v in (lo, hi) if v not in (None, "", 0)]
    if not vals:
        return None, "missing"
    mid = sum(vals) / len(vals)
    tag = "as_is"
    if currency == "INR":
        if mid < 150_000:           # INR annual pay below this is implausible -> monthly
            mid, tag = mid * 12, "monthly->annual"
    elif mid < 500:                 # e.g. 45/hr
        mid, tag = mid * 2080, "hourly->annual"
    usd = mid / APPROX_PER_USD.get(currency, 1.0)
    if usd < 3_000 or usd > 1_500_000:
        return None, "implausible"
    return mid, tag


def convert(amount: float, src: str, dst: str) -> float:
    if src == dst:
        return amount
    return amount / APPROX_PER_USD[src] * APPROX_PER_USD[dst]


def round_nice(x: float) -> int:
    if x <= 0:
        return 0
    step = 10 ** max(len(str(int(x))) - 2, 0)
    return int(round(x / step) * step)


# -------------------------------------------------------------- stats ------
class Stats(BaseModel):
    role: str = ""
    location: str = ""
    n_fetched: int = 0
    n_relevant: int = 0
    n_with_skills: int = 0
    n_employers: int = 0
    top_employers: list[dict] = []
    top_employer_share: float = 0.0
    top_titles: list[dict] = []
    median_age_days: Optional[float] = None
    pct_last_7d: Optional[float] = None
    pct_last_14d: Optional[float] = None
    n_salary: int = 0
    salary_disclosure_pct: float = 0.0
    salary_currency: str = ""
    salary_median: Optional[int] = None
    salary_p25: Optional[int] = None
    salary_p75: Optional[int] = None
    salary_spread: Optional[float] = None
    top_skills: list[dict] = []
    notes: list[str] = []


def _age_days(created: str, now: datetime) -> Optional[float]:
    try:
        dt = datetime.fromisoformat((created or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max((now - dt).total_seconds() / 86400, 0.0)


def compute_stats(postings: list[dict], analysis: dict[str, dict], *, role: str, location: str,
                  country: str, target_currency: Optional[str], n_fetched: int,
                  now: Optional[datetime] = None) -> Stats:
    """`postings` are the title-relevant postings; `analysis` maps id -> {relevant, skills}."""
    now = now or datetime.now(timezone.utc)
    s = Stats(role=role, location=location, n_fetched=n_fetched)
    kept = [p for p in postings if analysis.get(str(p["id"]), {}).get("relevant", True)]
    dropped = len(postings) - len(kept)
    if dropped:
        s.notes.append(f"{dropped} postings were judged off-topic by the analysis step and excluded.")
    s.n_relevant = len(kept)
    if not kept:
        return s

    # employers & titles
    emp = Counter(norm_company(p.get("company", "")) for p in kept)
    display = {}
    for p in kept:
        display.setdefault(norm_company(p.get("company", "")), p.get("company") or "Unknown")
    s.n_employers = len(emp)
    s.top_employers = [{"name": display[k], "count": c} for k, c in emp.most_common(5)]
    s.top_employer_share = round(emp.most_common(1)[0][1] / len(kept), 3)
    titles = Counter(re.sub(r"\s+", " ", (p.get("title") or "").strip()).title() for p in kept)
    s.top_titles = [{"title": t, "count": c} for t, c in titles.most_common(5) if t]

    # recency
    ages = sorted(a for a in (_age_days(p.get("created", ""), now) for p in kept) if a is not None)
    if ages:
        s.median_age_days = round(percentile(ages, 0.5), 1)
        s.pct_last_7d = round(100 * sum(a <= 7 for a in ages) / len(ages), 1)
        s.pct_last_14d = round(100 * sum(a <= 14 for a in ages) / len(ages), 1)

    # salary (one currency, one period: annual)
    local = COUNTRY_CURRENCY.get(country, "USD")
    target = (target_currency or local).upper()
    if target not in APPROX_PER_USD:
        s.notes.append(f"Currency {target} is not supported; reporting in {local}.")
        target = local
    s.salary_currency = target
    amounts, adj = [], Counter()
    for p in kept:
        a, tag = annualise(p, local)
        adj[tag] += 1
        if a is not None:
            amounts.append(convert(a, local, target))
    s.n_salary = len(amounts)
    s.salary_disclosure_pct = round(100 * len(amounts) / len(kept), 1)
    if adj["monthly->annual"] or adj["hourly->annual"]:
        s.notes.append(f"Salary normalisation: {adj['hourly->annual']} hourly and "
                       f"{adj['monthly->annual']} monthly figures were scaled to annual (heuristic).")
    if adj["predicted"]:
        s.notes.append(f"{adj['predicted']} postings carry only job-board *predicted* salaries; "
                       "treated as not disclosed.")
    if adj["implausible"]:
        s.notes.append(f"{adj['implausible']} implausible salary values were dropped.")
    if target != local:
        s.notes.append(f"Salaries converted {local}->{target} at a static approximate rate "
                       f"({APPROX_PER_USD[target]/APPROX_PER_USD[local]:.4g}); verify before sharing.")
    if amounts:
        amounts.sort()
        med, p25, p75 = (percentile(amounts, q) for q in (0.5, 0.25, 0.75))
        s.salary_median, s.salary_p25, s.salary_p75 = int(round(med)), int(round(p25)), int(round(p75))
        s.salary_spread = round((p75 - p25) / med, 3) if med else None

    # skills: counted ONCE per posting, variants merged
    counts: Counter = Counter()
    surfaces: dict[str, Counter] = defaultdict(Counter)
    n_with = 0
    for p in kept:
        keys = set()
        for raw in analysis.get(str(p["id"]), {}).get("skills", []):
            k, disp = canonical(raw)
            if k:
                keys.add(k)
                surfaces[k][disp] += 1
        if keys:
            n_with += 1
        counts.update(keys)
    s.n_with_skills = n_with
    s.top_skills = [
        {"skill": surfaces[k].most_common(1)[0][0], "count": c,
         "pct": round(100 * c / len(kept), 1)}
        for k, c in counts.most_common(15)
    ]
    return s


# --------------------------------------------------- confidence & facts ----
def confidence_for(dimension: str, n: int, *, spread: Optional[float] = None,
                   broadened: bool = False) -> str:
    if dimension == "compensation":
        if n >= CONF_SALARY_HIGH_N and (spread is not None and spread <= CONF_SALARY_MAX_SPREAD):
            level = "High"
        elif n >= CONF_SALARY_MED_N:
            level = "Medium"
        else:
            level = "Low"
    else:
        level = "High" if n >= CONF_HIGH_N else "Medium" if n >= CONF_MED_N else "Low"
    if broadened and level == "High":   # broadened search = less targeted evidence
        level = "Medium"
    return level


class Fact(BaseModel):
    id: str
    dimension: str
    text: str
    evidence_count: int
    confidence: str


def fmt_money(x: Optional[int], cur: str) -> str:
    return f"{cur} {x:,}" if x is not None else "n/a"


def build_facts(s: Stats, retries_used: int) -> list[Fact]:
    b = retries_used > 0
    facts: list[Fact] = []

    def add(dim, text, n, conf=None):
        facts.append(Fact(id=f"F{len(facts)+1}", dimension=dim, text=text, evidence_count=n,
                          confidence=conf or confidence_for(dim, n, broadened=b)))

    rec = ""
    if s.median_age_days is not None:
        rec = (f" Median posting age is {s.median_age_days} days and {s.pct_last_14d}% "
               f"were posted in the last 14 days.")
    add("demand", f"{s.n_relevant} relevant postings were analysed (of {s.n_fetched} fetched) from "
                  f"{s.n_employers} distinct employers.{rec}", s.n_relevant)
    emp = ", ".join(f"{e['name']} ({e['count']})" for e in s.top_employers)
    add("employers", f"Top hiring employers: {emp}. The largest single employer accounts for "
                     f"{round(s.top_employer_share*100, 1)}% of postings.", s.n_relevant)
    if s.n_salary:
        add("compensation",
            f"{s.n_salary} postings ({s.salary_disclosure_pct}%) disclose pay. Median annual pay is "
            f"{fmt_money(s.salary_median, s.salary_currency)}; the middle 50% earn "
            f"{fmt_money(s.salary_p25, s.salary_currency)} to {fmt_money(s.salary_p75, s.salary_currency)}.",
            s.n_salary, confidence_for("compensation", s.n_salary, spread=s.salary_spread, broadened=b))
    else:
        add("compensation", "No postings disclose employer-stated pay, so no salary range can be reported.",
            0, "Low")
    if s.top_skills:
        sk = ", ".join(f"{x['skill']} ({x['count']} of {s.n_relevant}, {x['pct']}%)" for x in s.top_skills[:8])
        add("skills", f"Most-requested skills, counted once per posting: {sk}.", s.n_with_skills)
    if s.top_titles:
        tt = ", ".join(f"{x['title']} ({x['count']})" for x in s.top_titles[:3])
        add("titles", f"Most common job titles: {tt}.", s.n_relevant)
    return facts


# ------------------------------------------------------ number grounding ---
_NUM = re.compile(r"\d[\d,]*\.?\d*")


def numbers_in(text: str) -> set[float]:
    out = set()
    for m in _NUM.findall(text or ""):
        m = m.replace(",", "").rstrip(".")
        try:
            out.add(round(float(m), 1))
        except ValueError:
            pass
    return out


def is_grounded(text: str, allowed_texts: list[str]) -> bool:
    """True if every non-trivial number in `text` appears in the allowed fact texts."""
    allowed = set()
    for t in allowed_texts:
        allowed |= numbers_in(t)
    return all(n in allowed or (n < 10 and float(n).is_integer()) for n in numbers_in(text))