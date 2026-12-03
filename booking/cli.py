from __future__ import annotations

import uuid
from pathlib import Path

import pydantic_ai

from booking.call import TERMINAL
from booking.llm import model_name, require_key
from booking.trace import jsonl_sink
from booking.wiring import build_call

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    try:
        require_key()
    except RuntimeError:
        print("OPENROUTER_API_KEY is not set. Export it and run again.")
        return 2
    pydantic_ai.BANNER_ENABLED = False
    session = f"cli-{uuid.uuid4().hex[:8]}"
    call = build_call(ROOT / "data", model_name(), session, jsonl_sink(ROOT / "traces" / f"{session}.jsonl"))
    print(f"agent> {call.greeting()}")
    while call.phase not in TERMINAL:
        try:
            text = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        try:
            print(f"agent> {call.handle(text)}")
        except Exception as e:  # keep the demo clean: no traceback mid-call
            print(f"agent> Sorry, something went wrong ({type(e).__name__}). Ending the call.")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
