from __future__ import annotations

import os
from collections.abc import Callable

import httpx

from voice.tools import TTSFailed

URL = "https://openrouter.ai/api/v1/audio/speech"
DEFAULT_MODEL = "google/gemini-3.8-flash-lite-tts"
DEFAULT_VOICE = "Kore"
INSTRUCTIONS = "Speak clearly, calmly, and warmly. Use a natural pace."
# Measured 2026-12-03 (flash-lite): 1.4 s for 22 chars, 2.8 s for 104, 3.7 s for a 190-char offer.
# 3 s cut most replies to text only, so the limit is 10 s.
DEFAULT_TIMEOUT = 10.0


def openrouter_tts(model: str | None = None, voice: str | None = None, timeout: float = DEFAULT_TIMEOUT, *,
                   transport: httpx.BaseTransport | None = None) -> Callable[[str], bytes]:
    """Return `speak(text) -> wav bytes` over OpenRouter (spec §3.8). Any failure raises `TTSFailed`.

    The key is read from `OPENROUTER_API_KEY` on each call and never logged. `transport` is for tests.
    """
    model = model or os.environ.get("TTS_MODEL") or DEFAULT_MODEL
    voice = voice or os.environ.get("TTS_VOICE") or DEFAULT_VOICE
    client = httpx.Client(timeout=timeout, transport=transport)

    def speak(text: str) -> bytes:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise TTSFailed("OPENROUTER_API_KEY is not set")
        body = {"model": model, "input": text, "voice": voice, "instructions": INSTRUCTIONS,
                "response_format": "wav"}
        try:
            response = client.post(URL, json=body, headers={"Authorization": f"Bearer {key}"})
        except httpx.HTTPError as exc:
            raise TTSFailed(type(exc).__name__) from exc
        if not response.is_success:
            raise TTSFailed(f"HTTP {response.status_code}")
        if not response.content:
            raise TTSFailed("empty audio")
        return response.content

    return speak
