"""Skill-name canonicalisation (merges 'Postgres'/'PostgreSQL') and a keyword
fallback extractor used when the LLM output is unusable."""
import re

_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "psql": "PostgreSQL", "js": "JavaScript", "javascript": "JavaScript",
    "ecmascript": "JavaScript", "es6": "JavaScript", "ts": "TypeScript",
    "typescript": "TypeScript", "node": "Node.js", "nodejs": "Node.js",
    "node.js": "Node.js", "node js": "Node.js", "react": "React", "reactjs": "React",
    "react.js": "React", "angularjs": "Angular", "angular": "Angular",
    "vue": "Vue.js", "vuejs": "Vue.js", "vue.js": "Vue.js",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "ml": "Machine Learning",
    "machine learning": "Machine Learning", "ms excel": "Excel",
    "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "ms office": "Microsoft Office", "microsoft office": "Microsoft Office",
    "powerbi": "Power BI", "power bi": "Power BI", "microsoft power bi": "Power BI",
    "aws": "AWS", "amazon web services": "AWS", "gcp": "Google Cloud",
    "google cloud platform": "Google Cloud", "google cloud": "Google Cloud",
    "azure": "Azure", "microsoft azure": "Azure", "sql": "SQL", "mysql": "MySQL",
    "golang": "Go", "c++": "C++", "cpp": "C++", "c#": "C#", "csharp": "C#",
    "python": "Python", "python3": "Python", "py": "Python",
    "genai": "Generative AI", "gen ai": "Generative AI", "generative ai": "Generative AI",
    "ci/cd": "CI/CD", "cicd": "CI/CD", "ci cd": "CI/CD",
    "dotnet": ".NET", ".net": ".NET", "asp.net": "ASP.NET", "nlp": "NLP",
    "llm": "LLMs", "llms": "LLMs", "large language models": "LLMs",
    "tableau": "Tableau", "looker": "Looker", "bigquery": "BigQuery",
    "big query": "BigQuery", "pyspark": "Spark", "apache spark": "Spark", "spark": "Spark",
    "scikit-learn": "scikit-learn", "sklearn": "scikit-learn", "scikit learn": "scikit-learn",
    "tensorflow": "TensorFlow", "pytorch": "PyTorch", "mongodb": "MongoDB",
    "mongo db": "MongoDB", "rest": "REST APIs", "rest api": "REST APIs",
    "rest apis": "REST APIs", "restful apis": "REST APIs", "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing", "etl": "ETL", "git": "Git", "github": "Git",
    "docker": "Docker", "java": "Java", "spring boot": "Spring Boot", "spring": "Spring Boot",
    "django": "Django", "flask": "Flask", "fastapi": "FastAPI", "pandas": "Pandas",
    "numpy": "NumPy", "airflow": "Airflow", "apache airflow": "Airflow",
    "snowflake": "Snowflake", "hadoop": "Hadoop", "kafka": "Kafka", "redis": "Redis",
    "terraform": "Terraform", "graphql": "GraphQL", "selenium": "Selenium",
    "jira": "Jira", "agile": "Agile", "scrum": "Scrum", "sas": "SAS", "vba": "VBA",
    "sap": "SAP", "salesforce": "Salesforce", "linux": "Linux", "statistics": "Statistics",
    "data visualization": "Data Visualization", "data visualisation": "Data Visualization",
    "data modeling": "Data Modeling", "data modelling": "Data Modeling",
    "microservices": "Microservices", "communication": "Communication",
    "stakeholder management": "Stakeholder Management", "r": "R",
}

_KEY_STRIP = re.compile(r"[^a-z0-9+#./ ]+")


def canonical(name: str) -> tuple[str, str]:
    """Return (merge_key, display_name) for a raw skill string."""
    raw = (name or "").strip()
    low = re.sub(r"\s+", " ", raw.lower())
    low = _KEY_STRIP.sub("", low).strip()
    if low in _ALIASES:
        disp = _ALIASES[low]
        return disp.lower(), disp
    squashed = low.replace(" ", "")
    for alias, disp in _ALIASES.items():
        if alias.replace(" ", "") == squashed:
            return disp.lower(), disp
    key = re.sub(r"[^a-z0-9+#]", "", low)
    disp = raw if (raw and not raw.islower()) else raw.title()
    return key, disp


# Single letters / very ambiguous words are excluded from keyword scanning.
_SCAN_TERMS = sorted(
    {a for a in _ALIASES if len(a) >= 3 and a not in {"rest", "spring", "node", "git", "sap"}}
    | {"git", "sap", "rest api"},
    key=len, reverse=True,
)


def keyword_skills(title: str, description: str, limit: int = 12) -> list[str]:
    """Deterministic fallback: scan text for known skill terms."""
    text = f"{title}\n{description}".lower()
    found: dict[str, str] = {}
    for term in _SCAN_TERMS:
        pat = r"(?<![a-z0-9+#.])" + re.escape(term) + r"(?![a-z0-9+#])"
        if re.search(pat, text):
            key, disp = canonical(term)
            found.setdefault(key, disp)
    return list(found.values())[:limit]