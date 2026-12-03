from __future__ import annotations

import os

DEFAULT_MODEL = "anthropic/claude-sonnet-5.5"


def model_name() -> str:
    return "openrouter:" + (os.environ.get("BOOKING_MODEL") or DEFAULT_MODEL)


def require_key() -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is not set; export it before calling the model.")
