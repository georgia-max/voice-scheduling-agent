"""App factories for uvicorn (M30). Run from the repo root:

    uvicorn --factory voice.main:create_demo_app   # echo call, no LLM: works today
    uvicorn --factory voice.main:create_main_app   # the real booking Call: needs OPENROUTER_API_KEY
"""
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pydantic_ai
from fastapi import FastAPI

from booking.guard import check
from booking.llm import model_name, require_key
from booking.trace import jsonl_sink
from booking.wiring import build_call
from voice.prerecorded import MSG_CLOSED, MSG_ESCALATED, MSG_GREETING, Prerecorded
from voice.server import create_app
from voice.tools import VoiceTools, no_stt
from voice.tts import openrouter_tts

ROOT = Path(__file__).resolve().parent.parent
pydantic_ai.BANNER_ENABLED = False  # M28: no first-run banner in the server log


def _voice_and_scripts() -> tuple[VoiceTools, Prerecorded]:
    voice = VoiceTools(transcribe=no_stt, speak=openrouter_tts())
    scripts = Prerecorded()
    if os.environ.get("OPENROUTER_API_KEY"):
        scripts.warm(voice.speak)  # once per process, only for scripts with no committed WAV
    return voice, scripts


def create_main_app() -> FastAPI:
    """The real wiring: one `build_call(...)` per browser session. Refuses to start without the key."""
    require_key()  # without it every non-red-flag turn would be a 500 (pydantic-ai UserError is not AgentFailed)
    voice, scripts = _voice_and_scripts()
    model = model_name()
    return create_app(voice, lambda session_id, trace: build_call(ROOT / "data", model, session_id, trace),
                      prerecorded=scripts, trace=jsonl_sink(ROOT / "traces" / "voice.jsonl"))


class DemoCall:
    """A no-LLM stand-in for `booking.call.Call`, to try the page with no key: the real guard, then an echo."""

    def __init__(self, session_id: str, trace: Callable[[dict], None]):
        self.session_id, self.trace, self.phase = session_id, trace, "TALKING"

    def greeting(self) -> str:
        return MSG_GREETING

    def handle(self, text: str) -> str:
        if self.phase != "TALKING":
            return MSG_CLOSED
        if check(text):
            self.phase = "ESCALATED"
            self.trace({"session_id": self.session_id, "event": "transition", "to": "ESCALATED", "reason": "red_flag"})
            return MSG_ESCALATED
        return f"Demo mode, no booking agent yet. You said: {text}"


def create_demo_app() -> FastAPI:
    voice, scripts = _voice_and_scripts()
    return create_app(voice, DemoCall, prerecorded=scripts, trace=jsonl_sink(ROOT / "traces" / "voice-demo.jsonl"))
