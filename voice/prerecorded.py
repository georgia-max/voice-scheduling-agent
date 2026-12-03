from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from voice.tools import TTSFailed

SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"

# Verbatim copies of the call scripts in booking/call.py, which owns them;
# tests/test_voice.py::TestFixedScripts::test_match_booking_call fails if the two drift.
MSG_GREETING = "Hi, this is the scheduling line. What can I help you with today?"
MSG_ESCALATED = "This may be an emergency. Please hang up and call 911 now. Goodbye."
MSG_DEFER_NON_BOOKING = ("That's handled by another team, and I can only book new appointments. "
                         "I'll pass your request along. Goodbye.")
MSG_DEFER_CALLBACK = "I wasn't able to find a slot that works today. Our scheduling desk will call you back. Goodbye."
MSG_DEFER_DEPT = "I wasn't able to match you to a department today. Connecting you with a human now."
MSG_GOODBYE = "No problem. Goodbye."
MSG_CLOSED = "This call has ended."
MSG_DIDNT_CATCH = "Sorry, I didn't catch that. Could you say it again?"


def placeholder_free(namespace: Mapping[str, object]) -> dict[str, str]:
    """`MSG_*` strings with no `{placeholder}`, keyed by lowercase name without the prefix."""
    return {name[4:].lower(): value for name, value in namespace.items()
            if name.startswith("MSG_") and isinstance(value, str) and "{" not in value}


CALL_SCRIPTS: dict[str, str] = placeholder_free(dict(globals()))

# Voice-only: the page asks this after 10 s of silence (POST /idle). Not a call turn, never sent to the LLM.
MSG_STILL_THERE = "Are you still there? Take your time; I'm here when you're ready."

FIXED_SCRIPTS: dict[str, str] = {**CALL_SCRIPTS, "still_there": MSG_STILL_THERE}


class Prerecorded:
    """Audio for the fixed scripts: committed `<name>.wav` files, plus `warm()` for any not yet committed.

    A fixed-script turn never calls TTS (spec §3.8): the server asks `audio(text)` and gets bytes or None.
    """

    def __init__(self, directory: Path = SCRIPTS_DIR, scripts: Mapping[str, str] = FIXED_SCRIPTS):
        self.scripts = dict(scripts)
        self._names = {text: name for name, text in self.scripts.items()}
        self._audio = {name: path.read_bytes() for name in self.scripts
                       if (path := Path(directory) / f"{name}.wav").is_file()}

    def is_fixed(self, text: str) -> bool:
        return text in self._names

    def audio(self, text: str) -> bytes | None:
        return self._audio.get(self._names.get(text, ""))

    def missing(self) -> list[str]:
        return [name for name in self.scripts if name not in self._audio]

    def warm(self, speak: Callable[[str], bytes]) -> list[str]:
        """Render each missing script once, in memory. Call before serving. Returns the names that failed."""
        failed = []
        for name in self.missing():
            try:
                self._audio[name] = speak(self.scripts[name])
            except TTSFailed:
                failed.append(name)
        return failed
