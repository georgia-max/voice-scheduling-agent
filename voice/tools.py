from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


class TTSFailed(Exception):
    """`speak` could not produce audio (HTTP error, timeout, no key). The turn still returns its text."""


class STTUnavailable(Exception):
    """No speech-to-text vendor is wired yet (spec §3.8); the server answers 501."""


@dataclass(frozen=True)
class VoiceTools:
    """The voice layer's tools. Positional signatures; any function, lambda or callable object fits."""

    transcribe: Callable[[bytes], str]
    speak: Callable[[str], bytes]


def no_stt(audio: bytes) -> str:
    """`transcribe` until an STT vendor is chosen."""
    raise STTUnavailable("speech-to-text is not wired yet; send text")
