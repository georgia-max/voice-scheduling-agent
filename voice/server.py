from __future__ import annotations

import base64
import binascii
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from voice.prerecorded import MSG_STILL_THERE, Prerecorded
from voice.tools import STTUnavailable, TTSFailed, VoiceTools

STATIC = Path(__file__).resolve().parent / "static"


class CallLike(Protocol):
    """What the server uses of `booking.call.Call` (Task 9)."""

    phase: Any

    def greeting(self) -> str: ...

    def handle(self, text: str) -> str: ...


# (session_id, trace) -> a fresh call. Real one: lambda sid, trace: build_call(data_dir, model, sid, trace).
CallFactory = Callable[[str, Callable[[dict], None]], CallLike]


class TurnIn(BaseModel):
    session_id: str
    text: str | None = None
    audio: str | None = None  # base64 audio; 501 until an STT vendor is chosen


class IdleIn(BaseModel):
    session_id: str


class Reply(BaseModel):
    session_id: str
    text: str
    audio: str | None  # base64 WAV, or null when there is no audio for this reply (M29)
    phase: str


class _Session:
    def __init__(self, call: CallLike):
        self.call = call
        self.lock = threading.Lock()  # one turn at a time per call


def _phase(call: CallLike) -> str:
    return str(getattr(call.phase, "value", call.phase))


def create_app(voice: VoiceTools, call_factory: CallFactory, *, prerecorded: Prerecorded | None = None,
               trace: Callable[[dict], None] | None = None) -> FastAPI:
    """The browser voice app. It gets `VoiceTools` and a call factory, never a vendor client (M30).

    Routes are plain `def`, so FastAPI runs them in a worker thread and a blocking `Call.handle` is safe.
    """
    prerecorded = prerecorded if prerecorded is not None else Prerecorded()
    emit = trace or (lambda event: None)
    sessions: dict[str, _Session] = {}
    app = FastAPI(title="Scheduling line")

    def audio_for(session_id: str, phase: str, text: str) -> str | None:
        if prerecorded.is_fixed(text):
            wav = prerecorded.audio(text)  # never a TTS call for a fixed script (spec §3.8, F8)
            if wav is None:
                emit({"session_id": session_id, "phase": phase, "event": "script_audio_missing"})
        else:
            try:
                wav = voice.speak(text)
            except TTSFailed as exc:
                emit({"session_id": session_id, "phase": phase, "event": "tts_failed", "error": str(exc)})
                wav = None
        return base64.b64encode(wav).decode("ascii") if wav is not None else None

    def reply(session_id: str, text: str, phase: str) -> Reply:
        return Reply(session_id=session_id, text=text, audio=audio_for(session_id, phase, text), phase=phase)

    def transcribe(audio_b64: str) -> str:
        try:
            audio = base64.b64decode(audio_b64, validate=True)
        except binascii.Error as exc:
            raise HTTPException(422, "audio must be base64") from exc
        try:
            return voice.transcribe(audio)
        except STTUnavailable as exc:
            raise HTTPException(501, str(exc)) from exc

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.post("/start")
    def start() -> Reply:
        session_id = f"web-{uuid.uuid4().hex[:8]}"
        call = call_factory(session_id, emit)
        sessions[session_id] = _Session(call)
        return reply(session_id, call.greeting(), _phase(call))

    @app.post("/turn")
    def turn(body: TurnIn) -> Reply:
        session = sessions.get(body.session_id)
        if session is None:
            raise HTTPException(404, "unknown session_id; POST /start first")
        text = transcribe(body.audio) if body.audio is not None else body.text
        if text is None:
            raise HTTPException(422, "send text or audio")
        with session.lock:
            answer = session.call.handle(text)
            phase = _phase(session.call)
        return reply(body.session_id, answer, phase)  # TTS runs after the turn is decided; it never changes phase

    @app.post("/idle")
    def idle(body: IdleIn) -> Reply:
        """The page heard nothing for 10 s: ask if the caller is still there. Not a turn; the call is untouched."""
        session = sessions.get(body.session_id)
        if session is None:
            raise HTTPException(404, "unknown session_id; POST /start first")
        phase = _phase(session.call)
        emit({"session_id": body.session_id, "phase": phase, "event": "idle_prompt"})
        return reply(body.session_id, MSG_STILL_THERE, phase)

    return app
