"""LLM calls with failover, rate-limit handling and a startup check.

Every call goes through `_failover`, which handles four kinds of failure differently:
- permanent (404 / bad key / no access): block that model for an hour, move on
- daily quota (429 with a per-day limit): block that model for an hour, move on
- rate limit (429 per-minute): wait the server's suggested delay ONCE, then retry; if it
  still fails, block that model briefly and move on to the fallback model
- anything else (malformed output, validation error): retry once with the error fed back

When every model is blocked or failing, StructuredOutputError is raised and the calling
node switches to its deterministic fallback, so the run never crashes.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Callable, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from talent_scout.config import build_llm, has_fallback, primary_model_name

T = TypeVar("T", bound=BaseModel)

MAX_WAIT_SECONDS = 30       # longest polite wait on a per-minute rate limit
DEFAULT_RETRY_SECONDS = 15  # used when the error does not say how long to wait

_PERMANENT = ("not_found", "404", "not found", "no longer available", "permission", "unauthorized",
              "401", "403", "api key not valid", "invalid api key", "incorrect api key", "authentication")
_RATE = ("429", "resource_exhausted", "rate limit", "rate_limit", "quota", "too many requests")
_DAILY = ("perday", "per day", "limit: 0", "daily")

_sleep = time.sleep          # patched in tests
_now = time.monotonic
_BLOCKED: dict[bool, float] = {}   # use_fallback -> monotonic time until which we skip that model
_LAST_CALL = 0.0


class StructuredOutputError(RuntimeError):
    """No model produced a usable result (all blocked, over quota, or malformed output)."""


def _short(message: str, n: int = 180) -> str:
    return message if len(message) <= n else message[:n] + "…"


def _classify(message: str) -> str:
    low = message.lower()
    if any(k in low for k in _RATE):
        return "daily" if any(k in low for k in _DAILY) else "rate_limit"
    if any(k in low for k in _PERMANENT):
        return "permanent"
    return "other"


def _retry_delay(message: str) -> float:
    m = re.search(r"retry in ([\d.]+)\s*s", message, re.I) or re.search(
        r"retrydelay['\"]?\s*:\s*['\"]?([\d.]+)\s*s", message, re.I)
    return min(float(m.group(1)) + 1, 120) if m else DEFAULT_RETRY_SECONDS


def _blocked(use_fallback: bool) -> bool:
    return _BLOCKED.get(use_fallback, 0.0) > _now()


def _block(use_fallback: bool, seconds: float) -> None:
    _BLOCKED[use_fallback] = _now() + seconds


def reset_blocks() -> None:
    _BLOCKED.clear()


def _throttle() -> None:
    """Optional pacing for low-quota keys: LLM_MIN_INTERVAL_SECONDS=7 keeps ~8 calls/minute."""
    global _LAST_CALL
    gap = float(os.getenv("LLM_MIN_INTERVAL_SECONDS", "0") or 0)
    if gap > 0:
        wait = _LAST_CALL + gap - _now()
        if wait > 0:
            _sleep(wait)
    _LAST_CALL = _now()


def _failover(call: Callable[[Any, str | None], Any], label: str) -> Any:
    order = [False] + ([True] if has_fallback() else [])
    last = ""
    for use_fallback in order:
        if _blocked(use_fallback):
            continue
        hint: str | None = None
        for attempt in range(2):
            try:
                _throttle()
                return call(build_llm(fallback=use_fallback), hint)
            except Exception as exc:  # noqa: BLE001 - provider and parse errors alike
                last = f"{type(exc).__name__}: {exc}"
                kind = _classify(last)
                if kind in ("permanent", "daily"):
                    _block(use_fallback, 3600)
                    break
                if kind == "rate_limit":
                    delay = _retry_delay(last)
                    if attempt == 0 and delay <= MAX_WAIT_SECONDS:
                        _sleep(delay)          # one polite wait, then retry the same model
                        continue
                    _block(use_fallback, delay)
                    break
                hint = last                     # malformed output: retry once with the error fed back
    kind = _classify(last) if last else "other"
    advice = {
        "permanent": " (model unavailable: check the model name and API key in .env)",
        "daily": " (daily quota used up: wait, switch model/key, or enable billing)",
        "rate_limit": " (rate limited: wait a minute, set LLM_MIN_INTERVAL_SECONDS, or use another model/key)",
    }.get(kind, "")
    raise StructuredOutputError(f"{label}: {_short(last) if last else 'all models temporarily unavailable'}{advice}")


def structured_invoke(schema: type[T], *, system: str, user: str) -> T:
    base: list[BaseMessage] = [SystemMessage(content=system), HumanMessage(content=user)]

    def call(llm: Any, hint: str | None) -> T:
        messages = list(base)
        if hint:
            messages.append(HumanMessage(
                content=f"Your previous output was invalid ({_short(hint, 300)}). "
                        f"Return ONLY output that strictly matches the {schema.__name__} schema."))
        out = llm.with_structured_output(schema).invoke(messages)
        if out is None:
            raise ValueError("model returned no parsable output")
        return schema.model_validate(out) if isinstance(out, dict) else out

    return _failover(call, schema.__name__)


def invoke_with_tools(messages: list[Any], tools: list[Any]) -> Any:
    """One tool-calling model turn, with the same failover and rate-limit handling."""
    return _failover(lambda llm, hint: llm.bind_tools(tools).invoke(messages), "tool-calling")


def preflight() -> tuple[str, str]:
    """One tiny call to the primary model. Returns (level, message), level in ok | warn | error.

    A 429 means the model name and key are fine but quota is limited, so that is a warning:
    the run will wait/fall back instead of being blocked. Set SKIP_PREFLIGHT=true to skip it.
    """
    if os.getenv("SKIP_PREFLIGHT", "").lower() in {"1", "true", "yes"}:
        return "ok", ""
    try:
        build_llm().invoke("Reply with the single word OK.")
        return "ok", ""
    except Exception as exc:  # noqa: BLE001
        text = f"{type(exc).__name__}: {exc}"
        kind = _classify(text)
        name = primary_model_name()
        if kind in ("rate_limit", "daily"):
            level = "warn" if (kind == "rate_limit" or has_fallback()) else "error"
            return level, (f"Model {name} is reachable but over its quota or rate limit "
                           f"({_short(text, 140)}). Runs will wait and retry, then use the fallback model. "
                           "On a free tier, set LLM_MIN_INTERVAL_SECONDS=7, pick another model, or enable billing.")
        return "error", f"Model {name} failed: {_short(text, 220)}"