"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()


class Settings:
    openai_api_key: str | None
    openai_model: str
    openai_fallback_model: str
    google_api_key: str | None
    google_model: str
    adzuna_app_id: str | None
    adzuna_app_key: str | None
    auto_approve_plan: bool

    def __init__(self) -> None:
        self.openai_api_key = os.getenv("OPENAI_API_KEY") or None
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.openai_fallback_model = os.getenv("OPENAI_FALLBACK_MODEL", "gpt-4o-mini")
        self.google_api_key = os.getenv("GOOGLE_API_KEY") or None
        self.google_model = os.getenv("GOOGLE_MODEL", "gemini-3.8-flash")
        self.adzuna_app_id = os.getenv("ADZUNA_APP_ID") or None
        self.adzuna_app_key = os.getenv("ADZUNA_APP_KEY") or None
        self.auto_approve_plan = os.getenv("AUTO_APPROVE_PLAN", "false").lower() in {
            "1",
            "true",
            "yes",
        }

    def has_llm(self) -> bool:
        return bool(self.openai_api_key or self.google_api_key)

    def has_adzuna(self) -> bool:
        return bool(self.adzuna_app_id and self.adzuna_app_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def build_llm(*, fallback: bool = False, temperature: float = 0) -> BaseChatModel:
    """Return the primary LLM, or the fallback model when `fallback=True`."""
    settings = get_settings()
    if settings.openai_api_key:
        from langchain_openai import ChatOpenAI

        model = settings.openai_fallback_model if fallback else settings.openai_model
        return ChatOpenAI(
            model=model,
            api_key=settings.openai_api_key,
            temperature=temperature,
        )
    if settings.google_api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.google_model,
            google_api_key=settings.google_api_key,
            temperature=temperature,
        )
    raise RuntimeError(
        "No LLM API key found. Set OPENAI_API_KEY or GOOGLE_API_KEY in .env"
    )
