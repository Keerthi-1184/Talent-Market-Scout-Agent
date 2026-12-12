"""Command-line runner with human-in-the-loop pauses on stdin."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from talent_scout.config import get_settings  # noqa: E402
from talent_scout.runtime import (  # noqa: E402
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
        print("\nPress Enter to approve, or paste JSON edits.")
    else:
        print(json.dumps(payload, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--request", "-r", required=True, help="Hiring request text")
    parser.add_argument("--user-id", default="cli-user")
    parser.add_argument(
        "--auto-approve-plan",
        action="store_true",
        help="Skip the search-plan approval pause",
    )
    parser.add_argument("--save-json", type=Path)
    parser.add_argument("--save-md", type=Path)
    args = parser.parse_args()

    settings = get_settings()
    if not settings.has_llm():
        print("Missing LLM key. Copy .env.example to .env and set OPENAI_API_KEY or GOOGLE_API_KEY.")
        return 1
    if not settings.has_adzuna():
        print("Missing Adzuna keys. Copy .env.example to .env and set ADZUNA_APP_ID / ADZUNA_APP_KEY.")
        return 1

    thread_id = new_thread_id()
    skip = args.auto_approve_plan or settings.auto_approve_plan
    print(f"Thread: {thread_id}")
    print("Running intake…")
    start_run(
        args.request,
        thread_id=thread_id,
        user_id=args.user_id,
        skip_plan_approval=skip,
    )

    while True:
        payload = pending_interrupt(thread_id, args.user_id)
        if payload is None:
            break
        _print_interrupt(payload)
        try:
            user_text = input("> ")
        except EOFError:
            user_text = ""
        if payload.get("type") == "approve_plan":
            text = user_text.strip()
            if not text:
                resume_run({"approved": True}, thread_id=thread_id, user_id=args.user_id)
            else:
                try:
                    resume_run(
                        {"approved": True, "edits": json.loads(text)},
                        thread_id=thread_id,
                        user_id=args.user_id,
                    )
                except json.JSONDecodeError:
                    resume_run(text, thread_id=thread_id, user_id=args.user_id)
        else:
            resume_run({"text": user_text}, thread_id=thread_id, user_id=args.user_id)

    from talent_scout.graph import graph
    from talent_scout.runtime import config_for

    final = graph.get_state(config_for(thread_id, args.user_id)).values
    md = final.get("brief_markdown") or ""
    brief = final.get("brief") or {}
    print("\n========== MARKET BRIEF ==========\n")
    print(md)
    if args.save_md:
        args.save_md.write_text(md, encoding="utf-8")
        print(f"Wrote {args.save_md}")
    if args.save_json:
        args.save_json.write_text(json.dumps(brief, indent=2), encoding="utf-8")
        print(f"Wrote {args.save_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
