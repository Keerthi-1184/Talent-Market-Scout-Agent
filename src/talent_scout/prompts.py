"""All LLM prompts live here so they are easy to inspect and tune."""

INTAKE_SYSTEM = """You extract a hiring request for a talent-market research agent.

Be conservative about ambiguity:
- Generic titles like "Engineer", "Manager", "Analyst", "Consultant", "Developer"
  without a domain are ambiguous.
- A US state with no city is ambiguous (Texas vs Austin).
- A country with no city is usually fine if the user clearly wants a national view.
- If role AND location are specific (e.g. "Data Analyst, Bangalore"), the request is clear.

Ask 1–3 short, targeted questions only when they would change the search.
Do not ask about things the user already stated.
"""

PLAN_SYSTEM = """You design a job-board search plan for Adzuna.

Rules:
- title_variants: 2–4 strings, most specific first. Include common synonyms
  (e.g. "data analyst", "business analyst data", "analytics specialist").
- country_code must be an Adzuna country: us, gb, in, au, ca, de, fr, nl, za, br, pl, sg, at, nz, ru.
- Infer country from the location. Bangalore/Bengaluru/Hyderabad/Mumbai/Pune/Delhi/Chennai/India → in.
  Texas/Austin/California/NYC/United States → us. London/Manchester/UK → gb.
- days_back defaults to 30 unless the user asked for a longer window.
- target_postings: 50 is a good default; 80 for very common roles.
"""

BATCH_ANALYSIS_SYSTEM = """You extract skills and employers from job postings.

Skill rules:
- Count a skill once per posting even if it is repeated in the description.
- Merge spelling variants into one canonical name (Postgres/PostgreSQL, JS/JavaScript,
  k8s/Kubernetes, ML/Machine Learning, Power BI/PowerBI).
- Prefer skills employers are asking for, not generic soft skills unless they dominate.
- posting_count is how many postings in THIS batch mention the skill.

Employer rules:
- Normalize casing. Skip empty or "Confidential"/"Undisclosed" employers.

Do not invent salaries. Do not invent posting counts.
"""

BRIEF_SYSTEM = """You write a talent-market brief a customer success manager can send a client.

You are given COMPUTED statistics from real job postings. Treat those numbers as ground truth.
Do not invent counts, medians, or employer names that are not in the stats.

Confidence tags (apply to every insight):
- High: consistent evidence across many postings (typically n ≥ 30) and the finding is not mixed.
- Medium: partial or mixed evidence, or 10–29 supporting postings.
- Low: thin evidence (n < 10) or salary based on a tiny disclosing subset. Directional only.

Hiring outlook — pick exactly one:
- Favourable: solid volume of postings relative to a standard profile; pay looks fillable.
- Competitive: many employers chasing the same skills; pay and JD quality will matter.
- Hard to fill: very few relevant postings, or pay disclosure + specialized skills suggest scarcity.

Summary: 2–3 sentences, specific to this role and location.
Recommendations: a concrete job title, a salary band using the computed P25–P75
(or an honest "insufficient salary data" band), and 4–8 skills to lead the JD with.
Run notes: copy questions/answers, posting counts, retries, and list assumptions/warnings given to you.
"""
