# Talent Market Scout: write-up

## Architecture

The agent is a **LangGraph `StateGraph`** with a typed `AgentState`. Nodes are small Python functions; **routing is in the graph** (conditional edges in `routing.py`), not hidden in prompts.

Flow: `intake` → (optional `clarify` loop) → `plan_search` → `approve_plan` → `fetch_postings` ⇄ `broaden_search` → `dispatch_analysis` → parallel `analyze_batch` → `merge_analysis` → `write_brief`.

**Why this shape.** Intake and clarify are separate so a clear request never pays for a human pause. Fetch is separate from plan so the same node can be retried with a wider plan, and postings accumulate across retries through a dedupe reducer. Analysis is map-reduce (`Send`) because 200+ postings will not fit one context window.

**Who computes what.** The LLM does the language work: extracting intent, choosing which tool calls to make, tagging each posting with `relevant` and its explicit skills, and writing prose. **Python computes every number**: relevant-posting counts, recency, employers, salary median and middle 50% (annualised, predicted pay excluded), skill counts (once per posting, variants merged) and confidence tags. The brief prompt receives computed *facts*; insight text with a number that is not in the facts is replaced by the fact itself, and recommended skills must exist in the data.

State, field by field: request fields; clarification questions/answers/rounds; search plan, retry count, accumulated postings and queries; batch results (append reducer); merged stats; brief; assumptions and warnings (append reducers). A `MemorySaver` checkpointer keeps a paused thread alive; an `InMemoryStore` remembers a user-stated currency across runs.

## Human-in-the-loop

**Pause 1 (required).** If intake marks the request ambiguous (generic role, state-level location, unknown country), `clarify` calls `interrupt({questions, ...})`. The run stops and the UI/CLI shows 1–3 questions. Resuming is `Command(resume=answers)` on the **same `thread_id`**; the node re-runs from the top, `interrupt()` returns the answers, and the request is re-extracted. Vague answers can trigger one more round; after two rounds the agent continues with documented assumptions, so it cannot loop forever.

**Pause 2 (recommended).** `approve_plan` interrupts with the drafted plan so a CSM can edit title variants, dates, radius or location before any API spend. Edits are validated against the `SearchPlan` schema; invalid edits are ignored and noted. `AUTO_APPROVE_PLAN` or the CLI flag skips it.

## Failure modes (honest)

- **Adzuna coverage is not the true market.** Niche titles and small cities under-count. The agent broadens at most twice and says so, but a thin board can still read as "Favourable" (few ads, so little demand) when talent is actually scarce. The outlook sees demand-side signals only.
- **Salary data is messy.** Many ads omit pay and Adzuna sometimes predicts salary. Predicted figures are excluded, so the pay sample is often small and tagged Medium or Low. Hourly/monthly detection is a heuristic; ambiguous values are dropped rather than guessed. Conversion to a non-local currency uses a static approximate rate.
- **Relevance is approximate.** A title-token filter plus the LLM's per-posting `relevant` flag; unusual titles can be missed, and look-alike titles can slip through.
- **Skills are a lower bound.** Adzuna descriptions are truncated snippets, and the LLM is told to list only explicit mentions. Synonym merging uses a hand-written alias table, so rare variants can still split.
- **Tool-calling fetch can under-query.** The model chooses the `search_jobs` calls. If it makes none, the node runs the plan's queries directly and records a warning.
- **In-memory persistence.** Paused threads and preferences vanish when the process restarts.
- **Samples need your keys.** They are produced by running the CLI against live data (see `samples/README.md`); nothing in them is hand-written.

## What's next

SQLite or Postgres checkpointer and store so pauses survive a restart; an embedding or LLM relevance classifier so adjacent roles cannot leak in; a persisted skill taxonomy; proper FX rates; streaming node progress in the UI; time-series snapshots to show demand trends; deployment on Streamlit Cloud or a small FastAPI host.