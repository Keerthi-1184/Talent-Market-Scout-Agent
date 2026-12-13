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
    google_fallback_model: str
    adzuna_app_id: str | None
    adzuna_app_key: str | None
    auto_approve_plan: bool

    def __init__(self) -> None:
        self.openai_api_key = os.getenv("OPENAI_API_KEY") or None
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        # A genuinely different model, used only if the primary fails twice.
        self.openai_fallback_model = os.getenv("OPENAI_FALLBACK_MODEL", "gpt-4o")
        self.google_api_key = os.getenv("GOOGLE_API_KEY") or None
        self.google_model = os.getenv("GOOGLE_MODEL", "gemini-3.8-flash")
        self.google_fallback_model = os.getenv("GOOGLE_FALLBACK_MODEL", "gemini-3.5-flash-lite")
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


def _make(provider: str, model: str, temperature: float) -> BaseChatModel:
    settings = get_settings()
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, api_key=settings.openai_api_key, temperature=temperature)
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model, google_api_key=settings.google_api_key, temperature=temperature
    )


def _primary() -> tuple[str, str]:
    s = get_settings()
    if s.openai_api_key:
        return "openai", s.openai_model
    if s.google_api_key:
        return "google", s.google_model
    raise RuntimeError("No LLM API key found. Set OPENAI_API_KEY or GOOGLE_API_KEY in .env")


def _fallback() -> tuple[str, str] | None:
    """A different model from the primary, or None if there isn't one."""
    s = get_settings()
    provider, model = _primary()
    if provider == "openai":
        if s.openai_fallback_model != model:
            return "openai", s.openai_fallback_model
        if s.google_api_key:
            return "google", s.google_model
        return None
    if s.google_fallback_model != model:
        return "google", s.google_fallback_model
    return None


def primary_model_name() -> str:
    provider, model = _primary()
    return f"{provider}:{model}"


def has_fallback() -> bool:
    try:
        return _fallback() is not None
    except RuntimeError:
        return False


def build_llm(*, fallback: bool = False, temperature: float = 0) -> BaseChatModel:
    """Return the primary LLM, or a *different* fallback model when `fallback=True`."""
    if fallback:
        choice = _fallback()
        if choice is None:
            raise RuntimeError("No fallback model configured")
    else:
        choice = _primary()
    return _make(choice[0], choice[1], temperature)