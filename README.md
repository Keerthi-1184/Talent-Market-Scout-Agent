# Talent Market Scout Agent

A **human-in-the-loop** LangGraph agent for customer success: type a hiring request, answer questions if the request is vague, and get an evidence-backed **talent market brief** (demand, pay, skills, hiring outlook) from **live Adzuna job postings**.

Built for the Joveo AI Enablement intern assessment. The assessment PDF is **not** in this repo.

## What it does

1. **Intake** — extracts role, location, seniority, work mode, currency into typed state.
2. **Clarify (HITL)** — if the request is ambiguous, the graph **pauses** with 1–3 questions and **resumes** on the same thread.
3. **Plan** — drafts title variants, country, date window, target volume. Optional second pause to approve/edit the plan.
4. **Fetch** — the model **calls** the Adzuna `search_jobs` tool, then we **dedupe**. If there are fewer than 15 postings, we **broaden and fetch again** (max twice).
5. **Analyse** — batches of postings go through the LLM in parallel (`Send`). Salary P25 / median / P75 are computed in Python.
6. **Brief** — Pydantic structured output as **JSON + Markdown**, with confidence tags and one hiring outlook.

```mermaid
flowchart TD
  start[START] --> intake
  intake -->|ambiguous| clarify
  clarify -->|still vague, under 2 rounds| clarify
  intake -->|clear| plan_search
  clarify -->|clear enough| plan_search
  plan_search --> approve_plan
  approve_plan -->|interrupt: edit or approve| fetch_postings
  fetch_postings -->|fewer than 15 and retries under 2| broaden_search
  broaden_search --> fetch_postings
  fetch_postings -->|enough or retries used| dispatch_analysis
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
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Fill `.env`:

| Variable | Why |
| --- | --- |
| `OPENAI_API_KEY` or `GOOGLE_API_KEY` | LLM for intake, tools, analysis, brief |
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | Free at [developer.adzuna.com](https://developer.adzuna.com/) |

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

The second command will print clarifying questions, wait on stdin, then continue.

## Sample runs

See `samples/`.

| Folder | Request | Pause? |
| --- | --- | --- |
| `samples/01_clear_data_analyst_bangalore` | Data Analyst, Bangalore | No clarify pause |
| `samples/02_ambiguous_engineer_texas` | Engineer, Texas | Clarify pause, then Austin + senior software |

Each folder has `request.txt`, `questions.md`, `brief.json`, `brief.md`. Regenerating them with your API keys before a live demo is recommended so numbers match a fresh Adzuna pull.

## Confidence tags (thresholds)

| Tag | When |
| --- | --- |
| **High** | Strong, consistent evidence, typically **n ≥ 30** — safe to share |
| **Medium** | Mixed evidence or **10–29** supporting postings — share with a caveat |
| **Low** | **n < 10** or a tiny salary-disclosing subset — directional only |

Hiring outlook is exactly one of **Favourable / Competitive / Hard to fill**, with a one-line reason.

## Known limitations

- Adzuna is not a census of all jobs; thin pulls can look like a hard market.
- Many ads omit pay; **predicted** Adzuna salaries are excluded from percentiles.
- Skill merging is LLM-based, not a fixed taxonomy.
- `MemorySaver` is in-process: restarting Streamlit starts a new graph unless `@st.cache_resource` keeps it (it does for a running session).
- Do not scrape job boards whose terms forbid it; this project only uses Adzuna’s API.

## File guide

Every path in the repo, and why it exists:

| File | What it is |
| --- | --- |
| `README.md` | This file: product, setup, run, limits |
| `WRITEUP.md` | One-page architecture / HITL / failure modes / what’s next |
| `.env.example` | Required keys, no secrets |
| `.gitignore` | Drops `.env`, venvs, caches, the assessment PDF |
| `requirements.txt` | LangGraph, LangChain, httpx, Streamlit, pydantic |
| `app.py` | Streamlit UI: start thread, show `interrupt()` payloads, `Command(resume=...)` |
| `cli.py` | Same graph over stdin for demos without a browser |
| `src/talent_scout/__init__.py` | Package version |
| `src/talent_scout/config.py` | Loads `.env`, builds OpenAI or Gemini chat model |
| `src/talent_scout/state.py` | **Typed graph state** — every field you should be able to explain |
| `src/talent_scout/schemas.py` | Pydantic models for intake, plan, postings, analysis, **MarketBrief** |
| `src/talent_scout/prompts.py` | All system prompts (intake, plan, batch analysis, brief) |
| `src/talent_scout/llm_utils.py` | `with_structured_output` + retry/fallback model |
| `src/talent_scout/salary.py` | Annualise + P25/median/P75 in one currency — **not** the LLM |
| `src/talent_scout/routing.py` | The two required decisions: clarify vs skip; fetch again vs analyse |
| `src/talent_scout/graph.py` | `StateGraph` wiring, `MemorySaver`, `InMemoryStore` |
| `src/talent_scout/runtime.py` | `start_run` / `resume_run` / `pending_interrupt` helpers |
| `src/talent_scout/tools/adzuna.py` | `@tool search_jobs` + retries on 429/5xx/timeouts |
| `src/talent_scout/nodes/intake.py` | Step 1 + load remembered currency from the Store |
| `src/talent_scout/nodes/clarify.py` | Step 2: `interrupt()` then re-extract |
| `src/talent_scout/nodes/plan.py` | Search plan + optional approval interrupt |
| `src/talent_scout/nodes/fetch.py` | Tool-calling loop, dedupe, broaden |
| `src/talent_scout/nodes/analyze.py` | `Send` fan-out, batch LLM extract, merge |
| `src/talent_scout/nodes/brief.py` | Structured brief + Markdown + save prefs |
| `samples/...` | Two required runs (clear vs ambiguous) |

## Design notes (interview)

- **Code owns numbers** (counts, percentiles, dedupe, retry caps). **Model owns** ambiguity, title variants, skill names, prose, outlook.
- `interrupt()` + `Command(resume=...)` + checkpointer is the required HITL pattern — not a fake `input()` inside a node (that would break a web resume).
- Broaden is a **node + edge**, not an unbounded LLM loop.

Write-up: [`WRITEUP.md`](WRITEUP.md).
