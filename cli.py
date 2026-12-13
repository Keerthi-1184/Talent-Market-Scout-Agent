"""Command-line runner with human-in-the-loop pauses on stdin."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from talent_scout.config import get_settings  # noqa: E402
from talent_scout.graph import graph  # noqa: E402
from talent_scout.llm_utils import preflight  # noqa: E402
from talent_scout.runtime import (  # noqa: E402
    config_for,
    new_thread_id,
    pending_interrupt,
    resume_run,
    start_run,
)


def _print_interrupt(payload: dict) -> None:
    kind = payload.get("type")
    print("\n--- Agent paused ---")
    if kind == "clarify":
        print(payload.get("reason") or "Need a bit more detail.")
        for i, q in enumerate(payload.get("questions") or [], 1):
            print(f"  {i}. {q}")
        print("\nType your answers (one block of text), then Enter.")
    elif kind == "approve_plan":
        print("Search plan:")
        print(json.dumps(payload.get("plan"), indent=2))
        print("\nPress Enter to approve, or paste JSON edits (e.g. {\"days_back\": 14}).")
    else:
        print(json.dumps(payload, indent=2))


def _ask(prompt: str = "> ") -> str:
    try:
        return input(prompt)
    except EOFError:
        return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--request", "-r", required=True, help="Hiring request text")
    parser.add_argument("--user-id", default="cli-user")
    parser.add_argument("--auto-approve-plan", action="store_true", help="Skip the search-plan approval pause")
    parser.add_argument("--save-json", type=Path)
    parser.add_argument("--save-md", type=Path)
    parser.add_argument("--save-questions", type=Path, help="Write the questions asked + answers given (for samples/)")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.has_llm():
        print("Missing LLM key. Copy .env.example to .env and set OPENAI_API_KEY or GOOGLE_API_KEY.")
        return 1
    if not settings.has_adzuna():
        print("Missing Adzuna keys. Copy .env.example to .env and set ADZUNA_APP_ID / ADZUNA_APP_KEY.")
        return 1

    level, message = preflight()
    if level == "error":
        print(f"{message}\nFix the model name or API key in .env (see .env.example), then run again.", file=sys.stderr)
        return 1
    if level == "warn":
        print(f"Warning: {message}\n")

    thread_id = new_thread_id()
    skip = args.auto_approve_plan or settings.auto_approve_plan
    print(f"Thread: {thread_id}\nRunning intake…")
    try:
        start_run(args.request, thread_id=thread_id, user_id=args.user_id, skip_plan_approval=skip)
        while (payload := pending_interrupt(thread_id, args.user_id)) is not None:
            _print_interrupt(payload)
            text = _ask().strip()
            if payload.get("type") == "approve_plan":
                if not text:
                    resume_run({"approved": True}, thread_id=thread_id, user_id=args.user_id)
                    continue
                try:
                    edits = json.loads(text)
                except json.JSONDecodeError:
                    print("Not valid JSON: approving the plan as drafted.")
                    resume_run({"approved": True}, thread_id=thread_id, user_id=args.user_id)
                    continue
                resume_run({"approved": True, "edits": edits}, thread_id=thread_id, user_id=args.user_id)
            else:
                resume_run({"text": text}, thread_id=thread_id, user_id=args.user_id)
    except Exception as exc:  # noqa: BLE001 - never show a raw traceback to a CSM
        print(f"\nThe run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    final = graph.get_state(config_for(thread_id, args.user_id)).values
    md = final.get("brief_markdown") or ""
    brief = final.get("brief") or {}
    print("\n========== MARKET BRIEF ==========\n")
    print(md)
    if args.save_md:
        args.save_md.parent.mkdir(parents=True, exist_ok=True)
        args.save_md.write_text(md, encoding="utf-8")
        print(f"Wrote {args.save_md}")
    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(brief, indent=2), encoding="utf-8")
        print(f"Wrote {args.save_json}")
    if args.save_questions:
        notes = brief.get("run_notes") or {}
        lines = ["# Clarifying questions", ""]
        qs = notes.get("questions_asked") or []
        if qs:
            lines += [f"{i}. {q}" for i, q in enumerate(qs, 1)]
            lines += ["", "## Answers given", "", notes.get("answers_given") or "(none)"]
        else:
            lines.append("None. The request was clear, so the graph skipped the clarify pause.")
        args.save_questions.parent.mkdir(parents=True, exist_ok=True)
        args.save_questions.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {args.save_questions}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())