# Appointment booking agent

A phone-style scheduling agent for one hospital. A patient describes a problem, the agent picks a department, asks for a name and time preferences, offers up to three real slots, reads the booking back, and writes it to `data/appointments.csv` only after an explicit yes. It books new appointments for the caller only; everything else is handed off. Built with Pydantic AI over OpenRouter.

## Setup

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENROUTER_API_KEY=...        # never committed
export BOOKING_MODEL=...             # optional, default anthropic/claude-sonnet-5.5
```

## Run

```
python3 -m booking.cli     # talk to the agent in the terminal
./check.sh                 # offline test suite (no key needed)
```

## Browser voice

Start the server from the repo root, then open http://localhost:8000:

```
set -a; source .env; set +a      # load OPENROUTER_API_KEY from .env (or export it)
.venv/bin/python -m uvicorn --factory voice.main:create_main_app --port 8000
```

- Restart: `pkill -f voice.main:create_main_app`, then run the start command again. Reload the page to start a new call.
- No key? `.venv/bin/python -m uvicorn --factory voice.main:create_demo_app --port 8000` runs the page over an echo call: red-flag check only, no LLM, and only the pre-recorded lines are spoken.
- Talk: press **Speak**, talk (pauses are fine), then **Confirm** to send or **Cancel** to drop it. Chrome or Safari; typing works everywhere.
- Replies are spoken with OpenRouter TTS (`TTS_MODEL`, default `google/gemini-3.8-flash-lite-tts`; `TTS_VOICE`, default `Kore`). Fixed scripts (greeting, 911 line, endings, "are you still there?") play from `voice/scripts/*.wav`; re-render them with `python3 -m voice.render_scripts --force`.
- 10 s of silence after the agent speaks: it asks once if you are still there.
- Bookings made in the browser go to `data/appointments.csv`; reset it with `git checkout data/appointments.csv`.

## Agents and their tools

| Agent | Kind | Receives | Fields | Real wiring |
|---|---|---|---|---|
| Booking agent `BookingAgent` | code | `BookingTools` | `load_doctors`, `load_schedule`, `load_appointments`, `append_appointment`, `now` | `csv_tools(data_dir)` |
| Scheduling assistant | Pydantic AI | `AssistantDeps(tools, state, trace)` | `find_slots`, `soonest`, `list_doctors`, `faq` | `BookingAgent` methods, `FAQ.answer` |
| Confirm agent | Pydantic AI | nothing (no tools) | output `Confirm` | model at run time |
| Call controller `Call` | code | `CallTools` | `red_flag`, `respond`, `confirm`, `book`, `lookups` | `build_call_tools(booking, faq, model)` |
| Voice layer | code | `VoiceTools` | `transcribe(audio)`, `speak(text)` | `no_stt` (browser recognizes speech), `openrouter_tts()` |
| Trace | code | `trace` argument | `trace(event: dict)` | `jsonl_sink(path)` |

Tools are plain callables, so any function, lambda or bound method with the right signature works in tests.

## What code enforces vs. what the prompt asks for

Code (the model cannot get around these):
- An offer has 1-3 slot ids, each returned by a lookup in this call and not declined (`ModelRetry` otherwise).
- Times and doctor names in an offer are rendered by code from slot labels, never written by the model.
- Booking happens only in the read-back phase, after the confirm agent says yes; `unclear` never advances.
- FAQ text fetched in a run must appear word for word in the reply.
- Departments, days, parts of day, FAQ topics and end reasons are enums; at most 6 model requests per assistant run.
- Red-flag check runs first on every turn; turn 15 without a booking defers to a callback.

Prompt (the model is asked, a live spot check verifies): propose one department and get a yes, ask for the name and preferences, never rank doctors, keep replies to one or two short sentences.

## Traces

Each CLI session writes one JSON line per event to `traces/<session>.jsonl` under the repo root. The browser server writes every session to `traces/voice.jsonl` (`tail -f` it to watch turns, `tts_failed` and `idle_prompt`).

## Known limitations

- Emergency detection is a keyword guard plus the model's judgement; it is not a clinical triage.
- One booking per call; no cancel or reschedule.
- Prompt-level rules are checked only by live spot checks, not by the offline suite.
- Demo data: fixed two-week horizon starting Monday 2026-12-07.
