# Talent Market Scout — write-up

## Architecture

The agent is a **LangGraph `StateGraph`** with a typed `AgentState`. Nodes are small Python functions; **routing is in the graph**, not hidden in prompts.

Flow: `intake` → (optional `clarify` loop) → `plan_search` → `approve_plan` → `fetch_postings` ⇄ `broaden_search` → `dispatch_analysis` → parallel `analyze_batch` → `merge_analysis` → `write_brief`.

**Why this shape.** Intake and clarify are separate so a clear request never pays for a human pause. Fetch is separate from plan so we can retry the same node with a wider plan. Analysis is map-reduce (`Send`) because 200+ postings will not fit in one context window. Salary percentiles are **computed in code** and injected into the brief prompt so the model cannot invent a median.

State is field-by-field: request fields, HITL questions/answers, search plan, postings, retry count, batch analyses (appended with a reducer), merged stats, brief, assumptions, warnings. A `MemorySaver` checkpointer keeps a paused thread alive. An `InMemoryStore` remembers currency preference across runs (stretch).

## Human-in-the-loop

**Pause 1 (required).** If intake marks the request ambiguous, the `clarify` node calls `interrupt({questions, ...})`. The process stops. The UI/CLI shows 1–3 questions. Resume is `Command(resume=answers)` on the **same `thread_id`**. The node then re-extracts. Vague answers can loop once more; after two rounds we continue with documented assumptions.

**Pause 2 (recommended).** `approve_plan` interrupts with the drafted plan so a CSM can edit title variants or location before any API spend. `AUTO_APPROVE_PLAN` / CLI flag skips it for unattended sample runs.

## Failure modes (honest)

- **Adzuna coverage ≠ the true market.** Niche titles and small cities under-count; we broaden at most twice and say so in run notes, but the brief can still look “hard to fill” when the board is thin, not when talent is scarce.
- **Salary data is messy.** Many ads omit pay; Adzuna sometimes predicts salary. Predicted figures are dropped, so n for the band is often small and tagged Medium/Low.
- **Skill extraction is LLM-judged.** Canonical merges (Postgres/PostgreSQL) are prompted, not a controlled vocabulary — two batches can still split a skill.
- **Tool-calling fetch can under-query.** The model chooses which `search_jobs` calls to make; a timid plan yields fewer postings than a hand-written pagination loop.
- **No live samples in git without keys.** The `samples/` files show the required shape; numbers should be regenerated with your Adzuna/LLM keys before an interview demo.

## What’s next

Replace MemorySaver with SQLite so pauses survive a process restart; add a relevance classifier so civil-engineer ads cannot leak into a software search; persist a skill taxonomy; stream node progress in the UI; deploy on Streamlit Cloud or a small FastAPI host.
