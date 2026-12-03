from __future__ import annotations

import base64
import json
import os
from enum import Enum

import httpx
import pytest
from fastapi.testclient import TestClient

from scripted import Script, call

from booking.guard import check
from booking.wiring import build_call
from voice.main import create_demo_app, create_main_app
from voice.prerecorded import CALL_SCRIPTS, FIXED_SCRIPTS, MSG_STILL_THERE, SCRIPTS_DIR, Prerecorded, placeholder_free
from voice.render_scripts import main as render_main
from voice.render_scripts import render
from voice.server import create_app
from voice.tools import TTSFailed, VoiceTools, no_stt
from voice.tts import DEFAULT_MODEL, DEFAULT_VOICE, INSTRUCTIONS, URL, openrouter_tts

GREETING_WAV = b"RIFF-greeting"
ESCALATED_WAV = b"RIFF-911"
SPOKEN = b"RIFF-dynamic"
REPLY = "What days and times work for you?"
needs_key = pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="OPENROUTER_API_KEY not set")


class Phase(str, Enum):  # mirrors booking.call.Phase
    TALKING = "TALKING"
    ESCALATED = "ESCALATED"


class FakeCall:
    """Stands in for booking.call.Call: the real guard, then a fixed reply."""

    def __init__(self, session_id, trace):
        self.session_id, self.trace = session_id, trace
        self.phase = Phase.TALKING
        self.heard = []

    def greeting(self):
        return FIXED_SCRIPTS["greeting"]

    def handle(self, text):
        self.heard.append(text)
        if check(text):
            self.phase = Phase.ESCALATED
            return FIXED_SCRIPTS["escalated"]
        return REPLY


class CallFactory:
    def __init__(self):
        self.calls = {}

    def __call__(self, session_id, trace):
        self.calls[session_id] = FakeCall(session_id, trace)
        return self.calls[session_id]


class Speak:
    def __init__(self, audio=SPOKEN, error=None):
        self.audio, self.error, self.texts = audio, error, []

    def __call__(self, text):
        self.texts.append(text)
        if self.error:
            raise self.error
        return self.audio


class Transcribe:
    def __init__(self, text):
        self.text, self.heard = text, []

    def __call__(self, audio):
        self.heard.append(audio)
        return self.text


def b64(data):
    return base64.b64encode(data).decode("ascii")


def make_scripts(tmp_path, **files):
    for name, data in files.items():
        (tmp_path / f"{name}.wav").write_bytes(data)
    return Prerecorded(tmp_path)


def make_client(tmp_path, speak=None, transcribe=no_stt, files=None):
    """Returns (client, factory, speak, events). `files` are test-only WAV bytes in tmp_path."""
    speak = speak or Speak()
    factory, events = CallFactory(), []
    scripts = make_scripts(tmp_path, **(files or {}))
    app = create_app(VoiceTools(transcribe, speak), factory, prerecorded=scripts, trace=events.append)
    return TestClient(app), factory, speak, events


def start(client):
    return client.post("/start").json()


class TestStart:
    def test_greets_with_the_committed_wav_and_no_tts(self, tmp_path):
        client, _, speak, _ = make_client(tmp_path, files={"greeting": GREETING_WAV})

        reply = start(client)

        assert reply["text"] == FIXED_SCRIPTS["greeting"]
        assert reply["audio"] == b64(GREETING_WAV)
        assert reply["phase"] == "TALKING"
        assert speak.texts == []

    def test_each_start_opens_its_own_call(self, tmp_path):
        client, factory, _, _ = make_client(tmp_path)

        first, second = start(client), start(client)

        assert first["session_id"] != second["session_id"]
        assert set(factory.calls) == {first["session_id"], second["session_id"]}


class TestTurn:
    def test_dynamic_reply_is_spoken(self, tmp_path):
        client, _, speak, _ = make_client(tmp_path)
        session_id = start(client)["session_id"]

        reply = client.post("/turn", json={"session_id": session_id, "text": "my knee hurts"}).json()

        assert reply == {"session_id": session_id, "text": REPLY, "audio": b64(SPOKEN), "phase": "TALKING"}
        assert speak.texts == [REPLY]

    def test_red_flag_plays_the_committed_911_wav_without_tts(self, tmp_path):
        client, _, speak, _ = make_client(tmp_path, files={"escalated": ESCALATED_WAV})
        session_id = start(client)["session_id"]

        reply = client.post("/turn", json={"session_id": session_id, "text": "I have chest pain"}).json()

        assert reply["text"] == FIXED_SCRIPTS["escalated"]
        assert reply["audio"] == b64(ESCALATED_WAV)
        assert reply["phase"] == "ESCALATED"
        assert speak.texts == []

    def test_fixed_script_with_no_wav_is_text_only_and_never_synthesised(self, tmp_path):
        client, _, speak, events = make_client(tmp_path)
        session_id = start(client)["session_id"]

        reply = client.post("/turn", json={"session_id": session_id, "text": "chest pain"}).json()

        assert reply["audio"] is None
        assert speak.texts == []
        assert events[-1]["event"] == "script_audio_missing"

    def test_tts_failure_sends_text_with_null_audio_and_keeps_phase(self, tmp_path):
        client, _, _, events = make_client(tmp_path, speak=Speak(error=TTSFailed("HTTP 503")))
        session_id = start(client)["session_id"]

        reply = client.post("/turn", json={"session_id": session_id, "text": "my knee hurts"}).json()

        assert (reply["text"], reply["audio"], reply["phase"]) == (REPLY, None, "TALKING")
        assert events[-1] == {"session_id": session_id, "phase": "TALKING", "event": "tts_failed",
                              "error": "HTTP 503"}

    def test_text_goes_to_its_own_session(self, tmp_path):
        client, factory, _, _ = make_client(tmp_path)
        a, b = start(client)["session_id"], start(client)["session_id"]

        client.post("/turn", json={"session_id": b, "text": "hello"})

        assert (factory.calls[a].heard, factory.calls[b].heard) == ([], ["hello"])

    def test_unknown_session_is_404(self, tmp_path):
        client, _, _, _ = make_client(tmp_path)

        response = client.post("/turn", json={"session_id": "nope", "text": "hi"})

        assert response.status_code == 404

    def test_neither_text_nor_audio_is_422(self, tmp_path):
        client, _, _, _ = make_client(tmp_path)
        session_id = start(client)["session_id"]

        response = client.post("/turn", json={"session_id": session_id})

        assert response.status_code == 422


class TestIdle:
    def test_asks_if_the_caller_is_there_with_the_prerecorded_wav(self, tmp_path):
        client, _, speak, events = make_client(tmp_path, files={"still_there": b"RIFF-still-there"})
        session_id = start(client)["session_id"]

        reply = client.post("/idle", json={"session_id": session_id}).json()

        assert reply == {"session_id": session_id, "text": MSG_STILL_THERE, "audio": b64(b"RIFF-still-there"),
                         "phase": "TALKING"}
        assert speak.texts == []
        assert events[-1] == {"session_id": session_id, "phase": "TALKING", "event": "idle_prompt"}

    def test_is_not_a_turn(self, tmp_path):
        client, factory, _, _ = make_client(tmp_path)
        session_id = start(client)["session_id"]

        client.post("/idle", json={"session_id": session_id})

        assert factory.calls[session_id].heard == []

    def test_unknown_session_is_404(self, tmp_path):
        client, _, _, _ = make_client(tmp_path)

        assert client.post("/idle", json={"session_id": "nope"}).status_code == 404


class TestAudioUpload:
    def test_is_501_until_stt_is_chosen(self, tmp_path):
        client, factory, _, _ = make_client(tmp_path)
        session_id = start(client)["session_id"]

        response = client.post("/turn", json={"session_id": session_id, "audio": b64(b"webm")})

        assert response.status_code == 501
        assert factory.calls[session_id].heard == []

    def test_transcript_drives_the_turn_once_stt_exists(self, tmp_path):
        transcribe = Transcribe("chest pain")
        client, _, _, _ = make_client(tmp_path, transcribe=transcribe)
        session_id = start(client)["session_id"]

        reply = client.post("/turn", json={"session_id": session_id, "audio": b64(b"webm")}).json()

        assert transcribe.heard == [b"webm"]
        assert reply["phase"] == "ESCALATED"

    def test_non_base64_audio_is_422(self, tmp_path):
        client, _, _, _ = make_client(tmp_path, transcribe=Transcribe("hi"))
        session_id = start(client)["session_id"]

        response = client.post("/turn", json={"session_id": session_id, "audio": "not base64!"})

        assert response.status_code == 422


class TestFixedScripts:
    def test_keeps_only_placeholder_free_messages(self):
        namespace = {"MSG_GOODBYE": "Bye.", "MSG_BOOKED": "Booked: {label}.", "NOTE_TAKEN": "Taken.", "x": 1}

        assert placeholder_free(namespace) == {"goodbye": "Bye."}

    def test_cover_every_spoken_ending(self):
        assert set(FIXED_SCRIPTS) == {"greeting", "escalated", "defer_non_booking", "defer_callback",
                                      "defer_dept", "goodbye", "closed", "didnt_catch", "still_there"}

    def test_match_booking_call(self):
        call = pytest.importorskip("booking.call", reason="booking/call.py lands with Task 9")

        assert placeholder_free(vars(call)) == CALL_SCRIPTS


class TestPrerecorded:
    def test_serves_committed_wavs_by_text(self, tmp_path):
        scripts = make_scripts(tmp_path, greeting=GREETING_WAV)

        assert scripts.audio(FIXED_SCRIPTS["greeting"]) == GREETING_WAV
        assert scripts.audio(FIXED_SCRIPTS["goodbye"]) is None
        assert not scripts.is_fixed(REPLY)

    def test_warm_renders_each_missing_script_once(self, tmp_path):
        scripts, speak = make_scripts(tmp_path, greeting=GREETING_WAV), Speak()

        scripts.warm(speak)
        scripts.warm(speak)

        assert sorted(speak.texts) == sorted(t for n, t in FIXED_SCRIPTS.items() if n != "greeting")
        assert scripts.audio(FIXED_SCRIPTS["escalated"]) == SPOKEN

    def test_warm_reports_failures_and_leaves_them_text_only(self, tmp_path):
        scripts = make_scripts(tmp_path)

        failed = scripts.warm(Speak(error=TTSFailed("HTTP 500")))

        assert failed == list(FIXED_SCRIPTS)
        assert scripts.audio(FIXED_SCRIPTS["escalated"]) is None


class TestRenderScripts:
    def test_writes_one_wav_per_script(self, tmp_path):
        written = render(Speak(), tmp_path)

        assert sorted(p.name for p in written) == sorted(f"{n}.wav" for n in FIXED_SCRIPTS)
        assert (tmp_path / "escalated.wav").read_bytes() == SPOKEN

    @pytest.mark.parametrize("force, expected", [(False, GREETING_WAV), (True, SPOKEN)])
    def test_keeps_existing_files_unless_forced(self, tmp_path, force, expected):
        (tmp_path / "greeting.wav").write_bytes(GREETING_WAV)

        render(Speak(), tmp_path, force=force)

        assert (tmp_path / "greeting.wav").read_bytes() == expected

    def test_main_without_key_exits_2(self, monkeypatch, capsys):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

        assert render_main([]) == 2
        assert "OPENROUTER_API_KEY" in capsys.readouterr().out


class Endpoint:
    """An httpx MockTransport handler: records requests, answers with a fixed response or raises."""

    def __init__(self, status=200, content=SPOKEN, error=None):
        self.status, self.content, self.error, self.requests = status, content, error, []

    def __call__(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return httpx.Response(self.status, content=self.content)


def make_speak(endpoint, **kwargs):
    return openrouter_tts(transport=httpx.MockTransport(endpoint), **kwargs)


class TestOpenrouterTts:
    @pytest.fixture(autouse=True)
    def env(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        monkeypatch.delenv("TTS_MODEL", raising=False)
        monkeypatch.delenv("TTS_VOICE", raising=False)

    def test_posts_the_spec_request(self):
        endpoint = Endpoint()

        audio = make_speak(endpoint)("Hello there.")

        request = endpoint.requests[0]
        assert audio == SPOKEN
        assert (request.method, str(request.url)) == ("POST", URL)
        assert request.headers["Authorization"] == "Bearer test-key"
        assert json.loads(request.content) == {"model": DEFAULT_MODEL, "input": "Hello there.", "voice": DEFAULT_VOICE,
                                               "instructions": INSTRUCTIONS, "response_format": "wav"}

    def test_env_picks_model_and_voice(self, monkeypatch):
        monkeypatch.setenv("TTS_MODEL", "google/gemini-3.8-flash-tts")
        monkeypatch.setenv("TTS_VOICE", "Puck")
        endpoint = Endpoint()

        make_speak(endpoint)("Hi.")

        body = json.loads(endpoint.requests[0].content)
        assert (body["model"], body["voice"]) == ("google/gemini-3.8-flash-tts", "Puck")

    @pytest.mark.parametrize("endpoint", [
        Endpoint(status=400), Endpoint(status=503), Endpoint(content=b""),
        Endpoint(error=httpx.ReadTimeout("slow")), Endpoint(error=httpx.ConnectError("down")),
    ], ids=["400", "503", "empty", "timeout", "connect"])
    def test_failures_raise_tts_failed(self, endpoint):
        with pytest.raises(TTSFailed):
            make_speak(endpoint)("Hi.")

    def test_missing_key_raises_tts_failed_without_a_request(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY")
        endpoint = Endpoint()

        with pytest.raises(TTSFailed):
            make_speak(endpoint)("Hi.")
        assert endpoint.requests == []


class TestRealCall:
    """The server over the real `build_call` (Task 11), the model scripted."""

    def make(self, tmp_path, data_dir, script, speak):
        scripts = make_scripts(tmp_path, escalated=ESCALATED_WAV)
        app = create_app(VoiceTools(no_stt, speak), lambda sid, trace: build_call(data_dir, script.model, sid, trace),
                         prerecorded=scripts)
        client = TestClient(app)
        return client, start(client)["session_id"]

    def test_assistant_reply_is_spoken(self, tmp_path, data_dir):
        script, speak = Script(call("say", text="Which day works for you?")), Speak()
        client, session_id = self.make(tmp_path, data_dir, script, speak)

        reply = client.post("/turn", json={"session_id": session_id, "text": "my knee hurts"}).json()

        assert reply == {"session_id": session_id, "text": "Which day works for you?", "audio": b64(SPOKEN),
                         "phase": "TALKING"}
        assert speak.texts == ["Which day works for you?"]

    def test_red_flag_plays_the_911_wav_with_no_model_and_no_tts(self, tmp_path, data_dir):
        script, speak = Script(), Speak()
        client, session_id = self.make(tmp_path, data_dir, script, speak)

        reply = client.post("/turn", json={"session_id": session_id, "text": "chest pain"}).json()

        assert (reply["audio"], reply["phase"]) == (b64(ESCALATED_WAV), "ESCALATED")
        assert (script.requests, speak.texts) == ([], [])


class TestMainApp:
    def test_refuses_to_start_without_a_key(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

        with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
            create_main_app()


class TestDemoApp:
    @pytest.fixture(autouse=True)
    def env(self, monkeypatch, tmp_path):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.setattr("voice.main.ROOT", tmp_path)  # traces land in tmp_path

    def test_starts_and_escalates_with_no_key(self):
        client = TestClient(create_demo_app())
        session_id = start(client)["session_id"]

        reply = client.post("/turn", json={"session_id": session_id, "text": "chest pain"}).json()

        assert (reply["text"], reply["phase"]) == (FIXED_SCRIPTS["escalated"], "ESCALATED")

    def test_serves_the_page(self):
        response = TestClient(create_demo_app()).get("/")

        assert response.status_code == 200 and "<audio" in response.text

    def test_page_has_a_speak_button_using_browser_speech_recognition(self):
        page = TestClient(create_demo_app()).get("/").text

        assert 'id="mic"' in page and "webkitSpeechRecognition" in page

    def test_page_confirms_speech_and_asks_after_10_s_of_silence(self):
        page = TestClient(create_demo_app()).get("/").text

        assert 'id="cancel"' in page and "continuous = true" in page
        assert "IDLE_MS = 10000" in page and '"/idle"' in page


@pytest.mark.live
@needs_key
class TestLive:
    def test_every_fixed_script_has_a_committed_wav(self):
        missing = [n for n in FIXED_SCRIPTS if not (SCRIPTS_DIR / f"{n}.wav").is_file()]

        assert missing == [], "run: python3 -m voice.render_scripts"

    def test_openrouter_returns_a_wav(self):
        audio = openrouter_tts(timeout=30.0)("I can help you find an appointment.")

        assert audio[:4] == b"RIFF" and audio[8:12] == b"WAVE"
