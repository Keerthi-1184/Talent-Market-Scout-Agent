# Talent Market Scout Agent

A **human-in-the-loop** LangGraph agent for customer success: type a hiring request, answer questions if the request is vague, and get an evidence-backed **talent market brief** (demand, pay, skills, hiring outlook) from **live Adzuna job postings**.

Built for the Joveo AI Enablement intern assessment. The assessment PDF is **not** in this repo.

## What it does

1. **Intake**: extracts role, location, seniority, work mode and currency into typed state.
2. **Clarify (HITL)**: if the request is ambiguous, the graph **pauses** with 1–3 questions and **resumes** on the same thread (`interrupt()` / `Command(resume=...)`). A vague answer can trigger one more pause; after two rounds the agent continues and records its assumptions.
3. **Plan**: drafts title variants, country, date window, radius and target volume. An optional second pause lets the user approve or edit the plan before any API call.
4. **Fetch**: the model **calls** the Adzuna `search_jobs` tool, and postings are **deduplicated** (by ID and by title+company+location). Postings are then filtered for **title relevance**. If there are fewer than `min_relevant` (default 30) relevant postings, the agent **broadens and fetches again** (at most twice), then continues and says so in the brief.
5. **Analyse**: relevant postings go to the LLM in parallel batches (`Send`; one call if ≤ 200 postings, batches of 100 above that). The LLM only tags **each posting** with `relevant` and its explicitly mentioned skills. **Every number is computed in Python**: counts, recency, top employers, salary median and middle 50%, skill counts (once per posting, spelling variants merged).
6. **Brief**: Pydantic structured output as **JSON + Markdown**. The LLM writes prose around computed *facts*; confidence tags, evidence counts, salary band and run notes are set by code.

```mermaid
flowchart TD
  start[START] --> intake
  intake -->|ambiguous| clarify
  clarify -->|still vague, under 2 rounds| clarify
  intake -->|clear| plan_search
  clarify -->|clear enough| plan_search
  plan_search --> approve_plan
  approve_plan -->|optional interrupt: approve or edit| fetch_postings
  fetch_postings -->|too few relevant and retries under 2| broaden_search
  broaden_search --> fetch_postings
  fetch_postings -->|enough, or retries used| dispatch_analysis
  dispatch_analysis -->|Send batches| analyze_batch
  dispatch_analysis -->|zero postings| merge_analysis
  analyze_batch --> merge_analysis
  merge_analysis --> write_brief
  write_brief --> endNode[END]
```

## Setup

Python 3.11+.

```bash
cd "Talent Market Scout Agent"
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# Windows: copy .env.example .env      macOS/Linux: cp .env.example .env
```

Fill `.env`:

| Variable | Why |
| --- | --- |
| `OPENAI_API_KEY` or `GOOGLE_API_KEY` | LLM for intake, tool calling, analysis, brief |
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | Free at [developer.adzuna.com](https://developer.adzuna.com/) |
| `OPENAI_MODEL`, `OPENAI_FALLBACK_MODEL`, `GOOGLE_MODEL`, `GOOGLE_FALLBACK_MODEL` | Optional. Check the names against your provider's current model list |
| `AUTO_APPROVE_PLAN` | `true` skips the second pause |

Never commit `.env`.

## How to run

**Web UI** (handles both pauses):

```bash
streamlit run app.py
```

**CLI**:

```bash
python cli.py -r "Data Analyst, Bangalore" --auto-approve-plan --save-md brief.md --save-json brief.json
python cli.py -r "Engineer, Texas"
```

The second command prints clarifying questions, waits on stdin, then continues.

**Tests** (offline, no API keys needed; they use a fake LLM and a fake jobs API):

```bash
pytest
```

## Sample runs

See `samples/`. They must be generated with your own keys (see `samples/README.md`) so every number comes from a real Adzuna pull.

| Folder | Request | Pause? |
| --- | --- | --- |
| `samples/01_clear_data_analyst_bangalore` | Data Analyst, Bangalore | No clarify pause |
| `samples/02_ambiguous_engineer_texas` | Engineer, Texas | Clarify pause, then your answers |

## Confidence tags (thresholds)

Confidence is **computed in code** from the number of postings behind each insight.

| Tag | Demand, employers, skills, titles | Pay |
| --- | --- | --- |
| **High** | 40 or more postings | 25 or more disclosed salaries **and** a tight spread: (P75 − P25) / median ≤ 0.6 |
| **Medium** | 15–39 postings | 10–24 disclosed salaries, or 25+ with a wide spread |
| **Low** | fewer than 15 postings | fewer than 10 disclosed salaries |

Why these numbers: below ~15 postings a single employer or recruiter re-post can dominate a percentage; at 40+ the top-skill percentages stop moving much when a few postings are added or removed. Salary needs a stricter bar because only a minority of ads disclose pay and pay ranges are skewed. If the search had to be **broadened**, High is capped at Medium, because broadened results are less targeted.

Hiring outlook is exactly one of **Favourable / Competitive / Hard to fill**, with a one-line reason. It is an inference from **demand-side** signals only (postings, recency, employer breadth, pay disclosure); the agent has no talent-supply data.

## Known limitations

- Adzuna is not a census of all jobs; thin pulls can look like a hard market, and a niche role can look "Favourable" just because few ads exist.
- Many ads omit pay. Adzuna's **predicted** salaries are excluded from percentiles. Hourly and monthly figures are scaled to annual with a heuristic (counted in run notes); ambiguous or implausible values are dropped.
- Currency conversion (only when the user asks for a non-local currency) uses a **static approximate** rate and is flagged in run notes.
- Relevance filtering is title-token overlap plus an LLM `relevant` flag; unusual titles can be missed.
- Adzuna descriptions are truncated snippets, so skill counts are a lower bound.
- `MemorySaver` / `InMemoryStore` are in-process: restarting the app loses paused threads and saved preferences.
- Only the user-stated currency is remembered across runs.
- Do not scrape job boards whose terms forbid it; this project only uses Adzuna's API.

## Design notes (interview)

- **State** (`state.py`): plain fields are overwritten; `queries_run`, `assumptions`, `data_warnings` and `batch_analyses` use an append reducer; `postings` uses `merge_postings` (append + dedupe) so retries accumulate instead of replacing.
- **Two routing decisions live in `routing.py`**, as conditional edges: clarify-or-skip, and enough-relevant-postings-or-broaden. Both read state only.
- **Why the LLM does not count**: asking a model for "how many postings mention X" is unreliable and untraceable. It tags each posting; Python counts. Skills are counted once per posting via a set, after `canonical()` merges variants.
- **Why `Send`**: batches are independent, so they run in parallel and merge through an append reducer.
- **Interrupt semantics**: `interrupt()` re-runs its node from the top on resume, so `clarify` does nothing with side effects before calling it.
- **Guardrails on the brief**: LLM text with a number that is not in the computed facts is replaced by the computed fact; recommended skills must exist in the data; the salary band comes from the computed P25–P75; if the LLM fails, a rule-based brief is produced.
- **Failure policy**: every LLM call goes through `structured_invoke` (retry with the error fed back, then a different fallback model, then a deterministic fallback in the caller). Jobs-API errors never crash the run; they become warnings in the brief.
- **Memory**: the `store` parameter is annotated plainly as `BaseStore`. With `from __future__ import annotations`, LangGraph does not inject a `BaseStore | None` parameter.

## File guide

| File | What it is |
| --- | --- |
| `README.md` | This file |
| `WRITEUP.md` | One-page architecture / HITL / failure modes / what's next |
| `.env.example` | Required keys, no secrets |
| `.gitignore` | Drops `.env`, venvs, caches, the assessment PDF |
| `requirements.txt` | Dependencies |
| `pytest.ini` | Test path config |
| `app.py` | Streamlit UI: start thread, show `interrupt()` payloads, `Command(resume=...)` |
| `cli.py` | Same graph over stdin; can save brief and question logs for `samples/` |
| `src/talent_scout/config.py` | Loads `.env`, builds the primary and fallback chat models |
| `src/talent_scout/state.py` | **Typed graph state** and reducers |
| `src/talent_scout/schemas.py` | Pydantic models: intake, plan, per-posting tags, **MarketBrief** |
| `src/talent_scout/prompts.py` | All system prompts |
| `src/talent_scout/llm_utils.py` | `structured_invoke`: retry with hint, fallback model, `StructuredOutputError` |
| `src/talent_scout/analytics.py` | Relevance, dedupe reducer, salary normalisation, stats, facts, confidence, number grounding |
| `src/talent_scout/skills.py` | Skill canonicalisation and keyword fallback extractor |
| `src/talent_scout/routing.py` | The two required routing decisions |
| `src/talent_scout/graph.py` | `StateGraph` wiring, `MemorySaver`, `InMemoryStore` |
| `src/talent_scout/runtime.py` | `start_run` / `resume_run` / `pending_interrupt` helpers |
| `src/talent_scout/tools/adzuna.py` | `@tool search_jobs`, retries on 429/5xx/timeouts, country inference |
| `src/talent_scout/nodes/intake.py` | Step 1 + load saved preferences from the Store |
| `src/talent_scout/nodes/clarify.py` | Step 2: `interrupt()` then re-extract |
| `src/talent_scout/nodes/plan.py` | Search plan + optional approval interrupt |
| `src/talent_scout/nodes/fetch.py` | Tool-calling loop, relevance filter, broaden |
| `src/talent_scout/nodes/analyze.py` | `Send` fan-out, per-posting tagging, merge into stats |
| `src/talent_scout/nodes/brief.py` | Grounded brief + Markdown + save preferences |
| `tests/` | Offline tests with a fake LLM and fake Adzuna |
| `samples/` | Two required runs (clear vs ambiguous) |