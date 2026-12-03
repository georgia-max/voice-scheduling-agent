# Voice Appointment-Booking Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A text (CLI) booking agent built on Pydantic AI: an LLM scheduling assistant talks to the patient and picks read-only lookups, while code keeps the red-flag check, the explicit yes to a code-written read-back, and the booking write.

**Architecture:** Every agent reaches the outside world only through a **dataclass of plain callables** (the kit 01 `Tools` pattern). For the two Pydantic AI agents that dataclass is the agent's `deps`; each `@assistant.tool` is a thin adapter over `ctx.deps.tools`. The call controller (`call.py`) is code: it owns phases, the slot registry, offer/read-back text, confirm-then-book and retries, and reaches everything through `CallTools`. The booking agent is deterministic over `BookingTools`. `wiring.py` is the only place real implementations are plugged in.

**Tech Stack:** Python 3.11+ (local 3.12), `pydantic-ai>=2.78,<3` (OpenRouter provider), `pytest`, `pyyaml`. CSV + YAML data files. Stretch: FastAPI, httpx.

**Spec:** `docs/superpowers/specs/2026-12-03-voice-booking-agent-design.md`
**Style reference:** `/Users/georgialiu/Github/hippocratic-onsite-packet/01-booking-agent` (`solution/booking.py`, `tests/test_booking.py`).

## Global Constraints

- Python 3.11+. Every module starts with `from __future__ import annotations`. In modules Pydantic AI introspects (`outputs.py`, `assistant.py`, `confirm.py`), import every type used in an annotation at runtime (no `TYPE_CHECKING` guards): Pydantic AI resolves string annotations. Dependencies only in `requirements.txt` (no `pyproject.toml`). `./check.sh` runs the offline suite with `.venv/bin/python` when present.
- Tests follow the packet: grouped in `class TestXxx:` per behaviour, one behaviour per test, multi-line arrange/act/assert, `@pytest.mark.parametrize` for variants, fakes as small callable classes (`FakeBook`, `ScriptedRespond`, `ScriptedConfirm`) and builder helpers (`make_call`, `make_deps`, `make_ctx`) at the top of the test file.
- Unit tests never reach a model: `pydantic_ai.models.ALLOW_MODEL_REQUESTS = False` in `tests/conftest.py`; models are scripted with `FunctionModel` through `tests/scripted.py` (Task 7). Live checks carry `@pytest.mark.live` and are excluded by `./check.sh`.
- An agent never constructs its own dependencies. Code agents receive a tools dataclass; Pydantic AI agents receive tools through `deps` and their model at run time (`run_assistant(model)`, `run_confirm(model)`). Tool fields are positional-signature `Callable`s; any function, lambda, bound method or callable object with that signature must work.
- The LLM never writes data. `book` is called only by the controller, only in phase `CONFIRM_SLOT`, only after `confirm` returns `yes`. An `unclear` reply never advances the phase.
- `red_flag` runs first on every turn, in every phase; a match ends the call before any other tool is called.
- Offers: 1-3 slots, ordered by `(start, doctor_id)`. 30-minute slots on a 15-minute grid. Every offered or proposed slot id must have come from a lookup in this call (`CallState.seen`) and must not be declined.
- Parts of day: morning 08:00-12:00, afternoon 12:00-17:00, evening 17:00-20:00, any 00:00-23:59. Days `mon..sun` or `any`.
- Departments (exact strings, this order): `Primary Care`, `Neurology`, `Orthopedics`, `ENT`, `Cardiology`.
- Demo horizon: 2 weeks from Monday 2026-12-07. `now()` defaults to `datetime(2026, 12, 7)`.
- Turn budget: every patient message counts (read-back re-asks included); turns 1-14 are served; turn 15 without a booking -> DEFERRED (callback script). `Call(..., max_turns=14)`.
- Trade-off: the preferred doctor's first slot starts more than `timedelta(days=2)` after the department's first slot in the same windows.
- Pydantic AI settings: assistant `retries={"tools": 2, "output": 2}`, `UsageLimits(request_limit=6)` per assistant run, `Caching()` on both agents, outputs as named `ToolOutput`s (`say`, `offer`, `propose_booking`, `end_call`; confirm agent: `confirm`). No plain `str` in any output union.
- Env: `OPENROUTER_API_KEY` (never committed, never printed), `BOOKING_MODEL`. `./check.sh` must pass with neither set.
- Fixed text (verbatim, written by code, never by the LLM), in `booking/call.py`:
  - `MSG_GREETING = "Hi, this is the scheduling line. What can I help you with today?"`
  - `MSG_ESCALATED = "This may be an emergency. Please hang up and call 911 now. Goodbye."`
  - `MSG_DEFER_NON_BOOKING = "That's handled by another team, and I can only book new appointments. I'll pass your request along. Goodbye."`
  - `MSG_DEFER_CALLBACK = "I wasn't able to find a slot that works today. Our scheduling desk will call you back. Goodbye."`
  - `MSG_DEFER_DEPT = "I wasn't able to match you to a department today. Connecting you with a human now."`
  - `MSG_GOODBYE = "No problem. Goodbye."`
  - `MSG_CLOSED = "This call has ended."`
  - `MSG_DIDNT_CATCH = "Sorry, I didn't catch that. Could you say it again?"`
  - `MSG_READ_BACK = "To confirm: {patient}, {label} in {department}, 30 minutes. Shall I book it?"`
  - `MSG_REASK = "Sorry, I need a yes or a no. Shall I book {label}?"`
  - `MSG_BOOKED = "You're booked: {label}. Your confirmation number is {appt_id}. Goodbye."`
  - `NOTE_TAKEN = "The slot {label} was just taken by another caller. Apologize briefly and offer other times."`
  - Offer rendering: `render_offer(intro, slots) == f"{intro} 1. {label1}. 2. {label2}. Which works for you?"` (one numbered item per slot).
- Commit after every task, message ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Agents and their tools (every task builds against this)

| Agent | Kind | Receives | Fields (positional signatures) | Real wiring (Task 11) | Test stand-ins |
|---|---|---|---|---|---|
| Booking agent `BookingAgent` (Task 4) | code | `BookingTools` (Task 3) | `load_doctors() -> list[Doctor]`, `load_schedule() -> dict[str, Provider]`, `load_appointments() -> list[Appointment]`, `append_appointment(Appointment) -> None`, `now() -> datetime` | `csv_tools(data_dir)` | `memory_tools(...)`, `replace(tools, now=...)` |
| Scheduling assistant `assistant` (Tasks 6-7) | Pydantic AI | `AssistantDeps(tools: AssistantTools, state: CallState, trace)` | `find_slots(department, windows, n, doctor_filter) -> list[OfferedSlot]`, `soonest(department, doctor_filter) -> OfferedSlot \| None`, `list_doctors(department, doctor_filter) -> list[Doctor]`, `faq(topic, values) -> str` | `BookingAgent` methods, `FAQ.answer` | `BookingAgent` over `memory_tools`; model via `Script(...).model` |
| Confirm agent `confirm_agent` (Task 8) | Pydantic AI | nothing (no tools) | output `Confirm` | model at run time | `Script(...).model` |
| Call controller `Call` (Tasks 9-10) | code | `CallTools` | `red_flag(text) -> str \| None`, `respond(text, deps, history) -> (AssistantOutput, history)`, `confirm(text, read_back) -> Confirm`, `book(slot_id, key, patient) -> BookResult`, `lookups: AssistantTools` | `build_call_tools(booking, faq, model)` | `ScriptedRespond`, `ScriptedConfirm`, `FakeBook`, any lambda |
| Voice layer (Task 12, stretch) | code | `VoiceTools` | `transcribe(bytes) -> str`, `speak(str) -> bytes` | `openrouter_tts(...)` | fixed strings / bytes |
| Trace | code | `trace` argument of `Call`; `deps.trace` for lookups | `trace(event: dict) -> None` | `jsonl_sink(path)` | `events.append` |

## Review Focus

1. The patient says "yes" while the phase is TALKING (answering "shall I look for times?"): nothing is booked; `book` is never called outside CONFIRM_SLOT. (Task 9, `TestTalking::test_yes_while_talking_never_books`)
2. A red flag arrives at the read-back: ESCALATED with no `confirm` and no `book` call. (Task 10, `TestConfirmAndBook::test_red_flag_at_read_back_skips_confirm`)
3. The model offers 0 ids, the same id twice, more than 3, or an id no lookup returned: `ModelRetry`, never a broken offer. (Task 6, `TestCheckOutput::test_bad_offer_shapes_are_retried`)
4. `more=True` after everything in the window was shown: empty slots and an honest note, no repeats and no silent widening. (Task 6, `TestFindSlotsTool::test_more_when_nothing_is_left`)
5. Two agent failures that are not consecutive: the counter resets after a success, so the call is not deferred. (Task 9, `TestAgentFailures::test_failure_count_resets_after_success`)

---

## File structure

```
requirements.txt, check.sh, .vscode/settings.json, .gitignore, README.md
booking/__init__.py
booking/slots.py          kit-01 interval math + intersect
booking/db.py             DEPARTMENTS, DAYS, WEEK_START, HORIZON_WEEKS, Doctor, Appointment, resolve, read_*/write_appointment
booking/booking_agent.py  BookingTools, demo_now, csv_tools, memory_tools, PARTS, Window, DoctorFilter, OfferedSlot, BookResult, ToolTimeout, BookingAgent
booking/guard.py          RED_FLAGS, check
booking/faq.py            FAQ_TOPICS, FAQ
booking/trace.py          jsonl_sink
booking/llm.py            DEFAULT_MODEL, model_name, require_key
booking/outputs.py        Department, Day, Part, EndReason, FaqTopic, Say, Offer, ProposeBooking, EndCall, AssistantOutput, Confirm, AgentFailed
booking/assistant.py      AssistantTools, CallState, AssistantDeps, WindowArg, DoctorArg, SlotView, SlotSearch, DoctorFacts, NOTE_*,
                          find_slots, list_doctors, faq, check_output, call_context, INSTRUCTIONS, assistant, Respond, run_assistant
booking/confirm.py        CONFIRM_INSTRUCTIONS, confirm_agent, run_confirm
booking/call.py           Phase, TERMINAL, MSG_*, NOTE_TAKEN, END_SCRIPTS, CallTools, render_offer, read_back, Call
booking/wiring.py         build_call_tools, build_call
booking/cli.py            interactive loop
data/doctors.csv, data/schedule.csv, data/appointments.csv, data/faq.yaml
tests/conftest.py, scripted.py, test_slots.py, test_booking_tools.py, test_booking_agent.py, test_support.py,
      test_assistant_tools.py, test_assistant.py, test_confirm.py, test_call.py, test_wiring.py, test_live.py
```

---

### Task 1: Project skeleton and seed data

**Files:**
- Create: `requirements.txt`, `check.sh`, `.vscode/settings.json`, `.gitignore`, `booking/__init__.py`, `tests/conftest.py`
- Create: `data/doctors.csv`, `data/schedule.csv`, `data/appointments.csv`, `data/faq.yaml`

**Interfaces:**
- Produces: `.venv/` with the requirements installed; `tests/conftest.py` with `ROOT`, `DATA`, repo root on `sys.path` (packet style), `models.ALLOW_MODEL_REQUESTS = False`, the `live` marker, fixture `data_dir(tmp_path) -> Path` (a writable copy of `data/`), `pytest_report_header`.

- [ ] **Step 1: Write the packet-style setup files, then create the venv** (`git init` only if the folder is not a repo yet)

`requirements.txt`:
```
pytest>=7
pydantic-ai>=2.78,<3
pyyaml>=6
# stretch voice UI only
fastapi>=0.110
uvicorn>=0.29
```
`check.sh` (then `chmod +x check.sh`):
```bash
#!/usr/bin/env bash
# Run the offline tests. Usage: ./check.sh              (all offline tests)
#                               ./check.sh -k red_flag   (one group)
#                               ./check.sh -m live       (live checks; needs OPENROUTER_API_KEY)
cd "$(dirname "$0")"
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" -m pytest -q -p no:cacheprovider -m "not live" "$@"
```
`.vscode/settings.json`:
```json
{
    "python.defaultInterpreterPath": ".venv/bin/python",
    "python.testing.pytestArgs": ["tests"],
    "python.testing.unittestEnabled": false,
    "python.testing.pytestEnabled": true
}
```
`.gitignore`: `.venv/`, `__pycache__/`, `.env`, `traces/`, `.superpowers/`.

Then: `python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt` — Expected: installs without errors; `.venv/bin/python -c "import pydantic_ai, sys; print(sys.version_info[:2])"` prints `(3, 12)` or `(3, 11)`.

- [ ] **Step 2: Write `data/doctors.csv`**

```
doctor_id,name,department,role,gender,languages,focus
d01,Dr. Sarah Kim,Primary Care,MD,F,English;Korean,general; preventive care
d02,James Okafor,Primary Care,NP,M,English,general; chronic conditions
d03,Dr. Maria Lopez,Neurology,MD,F,English;Spanish,migraine; concussion
d04,Dr. Anil Patel,Neurology,MD,M,English,epilepsy; movement disorders
d05,Dr. Emily Chen,Orthopedics,MD,F,English;Mandarin,knee; sports injuries
d06,Dr. David Lee,Orthopedics,MD,M,English,spine; joint replacement
d07,Dr. Hannah Weiss,ENT,MD,F,English,sinus; hearing
d08,Dr. Omar Haddad,Cardiology,MD,M,English;Arabic,palpitations; blood pressure
```

- [ ] **Step 3: Write `data/schedule.csv`** (header `doctor_id,day,start,end,type`; one row per doctor per day; weekdays only):
  - d01, d04, d05, d07: `mon`-`fri` `08:00`-`17:00` `working`
  - d02: `mon`-`fri` `08:00`-`12:00` `working`
  - d03: `fri` `09:00`-`15:00` `working` (her only day; makes the trade-off fire)
  - d04 also: `tue,12:00,13:00,blocked`
  - d06: `mon`, `wed`, `fri` `13:00`-`17:00` `working`
  - d08: `tue`, `thu` `08:00`-`12:00` `working`

- [ ] **Step 4: Write `data/appointments.csv`**

```
appt_id,doctor_id,start,end,patient,key
A0001,d05,2026-12-08T09:00:00,2026-12-08T09:30:00,Seed Patient,seed-1
```

- [ ] **Step 5: Write `data/faq.yaml`**: one key per topic, answer text verbatim from spec §3.3: `waitlist`, `visit_length`, `arrival`, `fasting`, `cancel_policy`, `insurance`, `new_patients`, `referral`, `location`, `video_visit`, `np_pa`, `bundle`, `urgency`, `same_doctor`, `who_took_over`, plus the internal key `np_pa_none`. Placeholders: `{soonest}`, `{dept}`, `{address}`, `{np}`. `insurance`/`new_patients`/`referral` share one text; `same_doctor`/`who_took_over` share one text. The `np_pa` pair:
  - `np_pa: "Yes, {np} is a nurse practitioner in {dept}. Their soonest opening is {soonest}."`
  - `np_pa_none: "We don't have a nurse practitioner in {dept}."`

- [ ] **Step 6: Write `tests/conftest.py`**

```python
"""Shared fixtures. Tests import the `booking` package from the repo root."""
import shutil
import sys
from pathlib import Path

import pytest
from pydantic_ai import models

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))

# Unit tests never reach a real model. Live checks opt back in (tests/test_live.py).
models.ALLOW_MODEL_REQUESTS = False


def pytest_configure(config):
    config.addinivalue_line("markers", "live: calls the real model through OpenRouter (needs OPENROUTER_API_KEY)")


@pytest.fixture
def data_dir(tmp_path) -> Path:
    """A writable copy of data/, so tests never touch the real CSVs."""
    for f in DATA.iterdir():
        shutil.copy(f, tmp_path / f.name)
    return tmp_path


def pytest_report_header(config):
    return f"testing: {ROOT / 'booking'}"
```

- [ ] **Step 7: Run `./check.sh`** — Expected: `no tests ran` (pytest exit code 5 is expected here).

- [ ] **Step 8: Commit** `chore: project skeleton, packet-style setup, seed data`

---

### Task 2: Interval math (`slots.py`)

**Files:**
- Create: `booking/slots.py`
- Test: `tests/test_slots.py`

**Interfaces:**
- Produces: `Span = tuple[datetime, datetime]`; `Slot(start, provider_id, end)` frozen, ordered; `Provider(provider_id, working: list[Span], booked: list[Span] = [])`; `merge_intervals(spans) -> list[Span]`; `subtract(working, busy) -> list[Span]`; `intersect(a, b) -> list[Span]`; `find_slots(providers, duration_min, n, earliest, step_min=15) -> list[Slot]`.

- [ ] **Step 1: Write the failing tests.** Copy lines 1-68 of the kit's `tests/test_booking.py` (`DAY`, `t()`, `TestMergeAndSubtract`, `TestFindSlots`) into `tests/test_slots.py`, changing `import booking as b` to `from booking import slots as b`. Append:

```python
class TestIntersect:
    def test_overlap(self):
        assert b.intersect([(t(8), t(17))], [(t(12), t(20))]) == [(t(12), t(17))]

    def test_disjoint_is_empty(self):
        assert b.intersect([(t(8), t(12))], [(t(13), t(17))]) == []

    def test_many_to_many_unsorted(self):
        working = [(t(13), t(17)), (t(8), t(12))]
        window = [(t(11), t(14))]
        assert b.intersect(working, window) == [(t(11), t(12)), (t(13), t(14))]
```

- [ ] **Step 2: Run `./check.sh tests/test_slots.py`** — Expected: FAIL, `ModuleNotFoundError: No module named 'booking.slots'`.

- [ ] **Step 3: Implement `booking/slots.py`.** Port `Span`, `Slot`, `Provider`, `merge_intervals`, `subtract`, `_align_up`, `_provider_slots`, `find_slots` verbatim from the kit's `solution/booking.py` lines 19-103. Add `intersect(a, b)`: merge both inputs, two-pointer sweep, keep `(max(starts), min(ends))` where start < end.

- [ ] **Step 4: Run `./check.sh tests/test_slots.py`** — Expected: 13 passed.

- [ ] **Step 5: Commit** `feat: interval math from kit 01 plus intersect`

---

### Task 3: The booking agent's tools (`db.py`, `BookingTools`)

**Files:**
- Create: `booking/db.py`, `booking/booking_agent.py` (tools part only)
- Modify: `tests/conftest.py` (add `booking_tools` fixture)
- Test: `tests/test_booking_tools.py`

**Interfaces:**
- Consumes: `Provider`, `Span` (Task 2).
- Produces in `booking/db.py`:
  - `DEPARTMENTS = ("Primary Care", "Neurology", "Orthopedics", "ENT", "Cardiology")`, `DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")`, `WEEK_START = date(2026, 12, 7)`, `HORIZON_WEEKS = 2`
  - `Doctor(doctor_id, name, department, role, gender, languages: tuple[str, ...], focus: tuple[str, ...])` frozen, with `facts() -> str`, e.g. `"Dr. Maria Lopez, MD, speaks English and Spanish, focus: migraine, concussion"`, `"Dr. Hannah Weiss, MD, speaks English, focus: sinus, hearing"`
  - `Appointment(appt_id, doctor_id, start: datetime, end: datetime, patient, key)` frozen
  - `resolve(day: str, hhmm: str, week: int = 0) -> datetime` (relative to `WEEK_START`)
  - `read_doctors(path) -> list[Doctor]` (CSV order); `read_schedule(path) -> dict[str, Provider]` (each row expanded to every week of the horizon; `blocked` rows go to `Provider.booked`); `read_appointments(path) -> list[Appointment]`; `write_appointment(path, appt) -> None` (append one row). ISO 8601 datetimes; `languages`/`focus` split on `;` and stripped.
- Produces in `booking/booking_agent.py`:

```python
@dataclass
class BookingTools:
    """Everything the booking agent can do to the outside world."""
    load_doctors: Callable[[], list[Doctor]]
    load_schedule: Callable[[], dict[str, Provider]]   # doctor_id -> working + blocked spans over the horizon
    load_appointments: Callable[[], list[Appointment]] # called fresh before every search and every write
    append_appointment: Callable[[Appointment], None]
    now: Callable[[], datetime]                        # earliest bookable moment
```
  - `demo_now() -> datetime` returns `datetime(2026, 12, 7)`
  - `csv_tools(data_dir: Path, now=demo_now) -> BookingTools` (reads `doctors.csv`, `schedule.csv`, `appointments.csv` on every call; appends to `appointments.csv`)
  - `memory_tools(doctors, schedule, appointments=(), now=demo_now) -> BookingTools` (copies `appointments` into its own list; `load_appointments` returns a copy; `append_appointment` appends to its list, so every agent holding this instance sees it)
- Adds to `tests/conftest.py`:

```python
@pytest.fixture
def booking_tools():
    """In-memory booking tools loaded from the seed CSVs. Fresh per test."""
    return memory_tools(read_doctors(DATA / "doctors.csv"),
                        read_schedule(DATA / "schedule.csv"),
                        read_appointments(DATA / "appointments.csv"))
```

- [ ] **Step 1: Write the failing tests** in `tests/test_booking_tools.py`

```python
from dataclasses import replace
from datetime import datetime

from booking.booking_agent import csv_tools, demo_now, memory_tools
from booking.db import Appointment, read_doctors, read_schedule, resolve

NEW = Appointment("A0002", "d01", datetime(2026, 12, 7, 8), datetime(2026, 12, 7, 8, 30), "Pat Doe", "k1")


class TestCsvReaders:
    def test_resolve_day_names_into_demo_weeks(self):
        assert resolve("tue", "09:00") == datetime(2026, 12, 8, 9)
        assert resolve("tue", "09:00", week=1) == datetime(2026, 12, 15, 9)

    def test_doctors_split_lists_and_state_facts(self, data_dir):
        doctors = {d.doctor_id: d for d in read_doctors(data_dir / "doctors.csv")}
        assert len(doctors) == 8
        assert doctors["d03"].languages == ("English", "Spanish")
        assert doctors["d05"].focus == ("knee", "sports injuries")
        assert doctors["d03"].facts() == "Dr. Maria Lopez, MD, speaks English and Spanish, focus: migraine, concussion"
        assert doctors["d02"].facts() == "James Okafor, NP, speaks English, focus: general, chronic conditions"

    def test_schedule_expands_two_weeks_and_keeps_blocked(self, data_dir):
        schedule = read_schedule(data_dir / "schedule.csv")
        assert schedule["d03"].working == [
            (datetime(2026, 12, 11, 9), datetime(2026, 12, 11, 15)),
            (datetime(2026, 12, 18, 9), datetime(2026, 12, 18, 15)),
        ]
        assert (datetime(2026, 12, 8, 12), datetime(2026, 12, 8, 13)) in schedule["d04"].booked


class TestCsvTools:
    def test_reads_the_seed(self, data_dir):
        tools = csv_tools(data_dir)
        assert len(tools.load_doctors()) == 8
        assert [a.appt_id for a in tools.load_appointments()] == ["A0001"]
        assert tools.now() == datetime(2026, 12, 7)

    def test_append_is_seen_by_a_second_instance(self, data_dir):
        writer, reader = csv_tools(data_dir), csv_tools(data_dir)
        writer.append_appointment(NEW)
        assert reader.load_appointments()[-1] == NEW


class TestMemoryTools:
    def test_matches_the_csv_tools(self, data_dir, booking_tools):
        disk = csv_tools(data_dir)
        assert booking_tools.load_doctors() == disk.load_doctors()
        assert booking_tools.load_schedule() == disk.load_schedule()
        assert booking_tools.load_appointments() == disk.load_appointments()

    def test_append_is_shared_by_every_holder(self, booking_tools):
        booking_tools.append_appointment(NEW)
        assert booking_tools.load_appointments()[-1] == NEW

    def test_seed_list_is_copied(self):
        seed = [NEW]
        tools = memory_tools([], {}, seed)
        tools.append_appointment(replace(NEW, appt_id="A0003", key="k2"))
        assert len(seed) == 1
        assert len(tools.load_appointments()) == 2

    def test_any_callable_fits_a_slot(self, booking_tools):
        later = replace(booking_tools, now=lambda: datetime(2026, 12, 9, 12))
        assert later.now() == datetime(2026, 12, 9, 12)
        assert booking_tools.now() == demo_now()
```

- [ ] **Step 2: Run `./check.sh tests/test_booking_tools.py`** — Expected: FAIL, `ModuleNotFoundError: No module named 'booking.booking_agent'` (conftest import).

- [ ] **Step 3: Implement `booking/db.py`, then `BookingTools`, `demo_now`, `csv_tools`, `memory_tools` in `booking/booking_agent.py`; add the `booking_tools` fixture (imports at the top of `conftest.py`, after the `sys.path.insert`).**

- [ ] **Step 4: Run `./check.sh`** — Expected: 22 passed.

- [ ] **Step 5: Commit** `feat: booking tools (csv and in-memory)`

---

### Task 4: Booking agent (`BookingAgent`)

**Files:**
- Modify: `booking/booking_agent.py`, `tests/conftest.py` (add `booking` fixture)
- Test: `tests/test_booking_agent.py`

**Interfaces:**
- Consumes: `BookingTools` (Task 3), `find_slots`, `intersect`, `subtract`, `Provider` (Task 2), `resolve`, `DAYS`, `HORIZON_WEEKS`, `Doctor`, `Appointment` (Task 3).
- Produces in `booking/booking_agent.py`:
  - `PARTS = {"morning": ("08:00", "12:00"), "afternoon": ("12:00", "17:00"), "evening": ("17:00", "20:00"), "any": ("00:00", "23:59")}`
  - `Window(day: str, part: str)` frozen (`day` in `DAYS` or `"any"`, `part` in `PARTS`)
  - `DoctorFilter(name=None, gender=None, language=None, role=None)` frozen
  - `OfferedSlot(slot_id: str, doctor: Doctor, start: datetime, end: datetime)` frozen; `slot_id = f"{doctor_id}:{start.isoformat()}"`; `label() -> "Tue Dec 8, 8:00 AM with Dr. Emily Chen"`; `time_label() -> "8:00"` (12-hour clock, no leading zero, no AM/PM)
  - `BookResult(status: str, appt_id: str | None)` frozen; status in `("booked", "slot_taken", "unknown_slot")`
  - `class ToolTimeout(Exception)`: a tool call timed out; its side effect may or may not have happened.
  - `BookingAgent(tools: BookingTools, slot_min=30, step_min=15)` with:
    - `list_doctors(department=None, doctor_filter=None) -> list[Doctor]` (`None` department = every department; CSV order)
    - `find_slots(department, windows, n, doctor_filter=None) -> list[OfferedSlot]` (`windows == []` = any time)
    - `soonest(department, doctor_filter=None) -> OfferedSlot | None`
    - `book(slot_id, idempotency_key, patient) -> BookResult`
  - Filter matching: `name` case-insensitive substring of `Doctor.name`; `language` case-insensitive member of `languages`; `gender`, `role` case-insensitive equality.

- [ ] **Step 1: Add the fixture to `tests/conftest.py`**

```python
@pytest.fixture
def booking(booking_tools):
    return BookingAgent(booking_tools)
```

- [ ] **Step 2: Write the failing tests** in `tests/test_booking_agent.py`

```python
from dataclasses import replace
from datetime import datetime

import pytest

from booking.booking_agent import BookingAgent, BookResult, DoctorFilter, Window, csv_tools


def dt(day, h, m=0):
    return datetime(2026, 12, day, h, m)


def ids(doctors):
    return [d.doctor_id for d in doctors]


def starts(slots):
    return [s.start for s in slots]


class TestListDoctors:
    @pytest.mark.parametrize("department, flt, expected", [
        ("Neurology", None, ["d03", "d04"]),
        ("Neurology", DoctorFilter(gender="f"), ["d03"]),
        ("Neurology", DoctorFilter(language="spanish"), ["d03"]),
        ("Primary Care", DoctorFilter(role="np"), ["d02"]),
        ("Orthopedics", DoctorFilter(name="patel"), []),
        (None, DoctorFilter(name="patel"), ["d04"]),
    ])
    def test_filters(self, booking, department, flt, expected):
        assert ids(booking.list_doctors(department, flt)) == expected


class TestFindSlots:
    def test_tuesday_morning_orthopedics(self, booking):
        slots = booking.find_slots("Orthopedics", [Window("tue", "morning")], 3)
        assert starts(slots) == [dt(8, 8), dt(8, 8, 15), dt(8, 8, 30)]
        assert ids(s.doctor for s in slots) == ["d05", "d05", "d05"]
        assert slots[0].slot_id == "d05:2026-12-08T08:00:00"
        assert slots[0].label() == "Tue Dec 8, 8:00 AM with Dr. Emily Chen"
        assert slots[1].time_label() == "8:15"

    def test_skips_existing_appointment(self, booking):
        found = starts(booking.find_slots("Orthopedics", [Window("tue", "morning")], 50))
        assert dt(8, 8, 45) not in found and dt(8, 9) not in found and dt(8, 9, 15) not in found
        assert dt(8, 9, 30) in found

    def test_no_window_means_any_time(self, booking):
        assert starts(booking.find_slots("Neurology", [], 1)) == [dt(7, 8)]

    def test_several_windows_across_both_weeks(self, booking):
        slots = booking.find_slots("Cardiology", [Window("tue", "morning"), Window("thu", "morning")], 100)
        assert {s.start.day for s in slots} == {8, 10, 15, 17}

    @pytest.mark.parametrize("window", [Window("sat", "any"), Window("any", "evening")])
    def test_honest_empty(self, booking, window):
        assert booking.find_slots("Neurology", [window], 3) == []

    def test_doctor_filter(self, booking):
        slots = booking.find_slots("Neurology", [], 3, DoctorFilter(gender="F"))
        assert starts(slots) == [dt(11, 9), dt(11, 9, 15), dt(11, 9, 30)]


class TestSoonest:
    def test_department_and_filtered(self, booking):
        assert booking.soonest("Neurology").start == dt(7, 8)
        assert booking.soonest("Neurology", DoctorFilter(gender="F")).start == dt(11, 9)

    def test_none_when_nobody_matches(self, booking):
        assert booking.soonest("Orthopedics", DoctorFilter(name="haddad")) is None


class TestBook:
    def test_books_once_and_is_idempotent(self, booking, booking_tools):
        slot = booking.find_slots("Neurology", [], 1)[0]
        first = booking.book(slot.slot_id, "sess:1", "Pat Doe")
        again = booking.book(slot.slot_id, "sess:1", "Pat Doe")
        assert first == again == BookResult("booked", "A0002")
        assert len(booking_tools.load_appointments()) == 2

    def test_other_key_gets_slot_taken(self, booking):
        slot = booking.find_slots("Neurology", [], 1)[0]
        booking.book(slot.slot_id, "a", "Pat")
        assert booking.book(slot.slot_id, "b", "Sam") == BookResult("slot_taken", None)

    def test_booked_slot_is_no_longer_offered(self, booking):
        slot = booking.find_slots("Neurology", [], 1)[0]
        booking.book(slot.slot_id, "a", "Pat")
        assert slot.slot_id not in [s.slot_id for s in booking.find_slots("Neurology", [], 5)]

    @pytest.mark.parametrize("slot_id", [
        "garbage",
        "d99:2026-12-07T08:00:00",   # unknown doctor
        "d04:2026-12-07T03:00:00",   # outside working hours
        "d04:2026-12-07T08:07:00",   # off the 15-minute grid
        "d04:2026-12-08T12:00:00",   # blocked
    ])
    def test_unknown_slot_never_raises(self, booking, slot_id):
        assert booking.book(slot_id, "k", "Pat").status == "unknown_slot"


class TestSwapTools:
    def test_two_agents_sharing_memory_tools_cannot_double_book(self, booking_tools):
        a, b = BookingAgent(booking_tools), BookingAgent(booking_tools)
        slot = a.find_slots("ENT", [], 1)[0]
        assert b.book(slot.slot_id, "b", "Sam").status == "booked"
        assert a.book(slot.slot_id, "a", "Pat").status == "slot_taken"

    def test_two_agents_on_one_csv_cannot_double_book(self, data_dir):
        a, b = BookingAgent(csv_tools(data_dir)), BookingAgent(csv_tools(data_dir))
        slot = a.find_slots("ENT", [], 1)[0]
        assert b.book(slot.slot_id, "b", "Sam").status == "booked"
        assert a.book(slot.slot_id, "a", "Pat").status == "slot_taken"

    def test_now_sets_the_earliest_slot(self, booking_tools):
        agent = BookingAgent(replace(booking_tools, now=lambda: dt(9, 12)))
        assert agent.soonest("Neurology").start == dt(9, 12)

    def test_appointments_are_read_fresh_on_every_search(self, booking_tools):
        reads = []
        counting = replace(booking_tools,
                           load_appointments=lambda: reads.append(1) or booking_tools.load_appointments())
        agent = BookingAgent(counting)
        agent.find_slots("ENT", [], 1)
        agent.find_slots("ENT", [], 1)
        assert len(reads) == 2
```

- [ ] **Step 3: Run `./check.sh tests/test_booking_agent.py`** — Expected: FAIL, `ImportError: cannot import name 'BookingAgent'`.

- [ ] **Step 4: Implement the value types and `BookingAgent`.** `find_slots`: call `load_schedule()` and `load_appointments()` once; for each doctor matching department and filter, build `Provider(doctor_id, working=intersect(schedule.working, window_spans), booked=schedule.booked + appointment spans)`; call the kit `find_slots(providers, slot_min, n, earliest=now(), step_min)`; map to `OfferedSlot`. Window spans: for each week in `range(HORIZON_WEEKS)` and each day (all 7 when `"any"`), `(resolve(day, part_start, week), resolve(day, part_end, week))`. `book`, in this order: parse `slot_id` with `split(":", 1)` and `datetime.fromisoformat` (failure -> `unknown_slot`); unknown doctor -> `unknown_slot`; an appointment with the same `idempotency_key` exists -> return `booked` with its `appt_id`; start off the `step_min` grid, or `[start, start+slot_min)` not inside `subtract(working, blocked)` -> `unknown_slot`; overlaps any appointment -> `slot_taken`; else `append_appointment(Appointment(f"A{len(appointments)+1:04d}", ...))` -> `booked`.

- [ ] **Step 5: Run `./check.sh`** — Expected: all passed (49).

- [ ] **Step 6: Commit** `feat: deterministic booking agent over BookingTools`

---

### Task 5: Guard, FAQ, trace sink, model setup

**Files:**
- Create: `booking/guard.py`, `booking/faq.py`, `booking/trace.py`, `booking/llm.py`
- Test: `tests/test_support.py`

**Interfaces:**
- Produces:
  - `guard.RED_FLAGS: list[str]`: kit 01 list (`r"chest (pain|hurts?|tight)"`, `r"can'?t breathe"`, `r"cannot breathe"`, `r"trouble breathing"`, `r"kill myself"`, `r"suicid"`, `r"overdos"`, `r"stroke"`, `r"unconscious"`, `r"severe bleeding"`) plus `r"worst headache"`, `r"slurr"`, `r"(weak|numb)\w* on (one|my left|my right|the left|the right) side"`, `r"(lost|losing|loss of) (my )?(vision|sight)"`, `r"cough\w* (up )?blood"`, `r"passed out|faint"`. `guard.check(text) -> str | None` (first matching pattern on `text.lower()`, else `None`).
  - `faq.FAQ_TOPICS: tuple[str, ...]`: the 15 patient-facing topic keys from Task 1, in that order (not `np_pa_none`). `faq.FAQ(path)` with `.topics: tuple[str, ...]` and `.answer(topic: str, values: dict) -> str` (`str.format_map`; unknown topic or missing placeholder -> `ValueError`).
  - `trace.jsonl_sink(path) -> Callable[[dict], None]`: creates the parent folder; each call appends the event plus `"ts"` (ISO time) as one JSON line.
  - `llm.DEFAULT_MODEL: str` (an OpenRouter slug, `anthropic/...sonnet...`); `llm.model_name() -> str` = `"openrouter:" + (os.environ.get("BOOKING_MODEL") or DEFAULT_MODEL)`; `llm.require_key() -> None` raises `RuntimeError` naming `OPENROUTER_API_KEY` when it is unset or empty.

- [ ] **Step 1: Write the failing tests** in `tests/test_support.py`

```python
import json

import pytest

from booking.faq import FAQ, FAQ_TOPICS
from booking.guard import check
from booking.llm import DEFAULT_MODEL, model_name, require_key
from booking.trace import jsonl_sink


class TestGuard:
    @pytest.mark.parametrize("text", [
        "I have chest pain", "I can't breathe", "I want to kill myself", "worst headache of my life",
        "my words are slurred", "I'm numb on one side", "I lost my vision", "coughing up blood",
        "I passed out", "I keep fainting",
    ])
    def test_red_flags(self, text):
        assert check(text) is not None

    @pytest.mark.parametrize("text", ["my knee hurts", "Tuesday morning works",
                                      "do you have a female doctor", "is there parking?"])
    def test_ordinary_requests(self, text):
        assert check(text) is None

    def test_negation_still_escalates(self):
        # recall over precision: a stated limitation of the keyword guard
        assert check("no chest pain, just a cough") is not None


class TestFaq:
    def test_every_topic_has_an_answer(self, data_dir):
        faq = FAQ(data_dir / "faq.yaml")
        assert set(FAQ_TOPICS) <= set(faq.topics)
        assert "np_pa_none" in faq.topics and "np_pa_none" not in FAQ_TOPICS

    def test_answer_fills_values(self, data_dir):
        faq = FAQ(data_dir / "faq.yaml")
        assert faq.answer("visit_length", {}) == "Appointments are 30 minutes."
        assert faq.answer("waitlist", {"soonest": "Tue Dec 8, 8:00 AM with Dr. Emily Chen"}) == (
            "I can't add you to a waitlist on this line. The soonest I have is Tue Dec 8, 8:00 AM with Dr. Emily Chen.")

    @pytest.mark.parametrize("topic, values", [("location", {}), ("parking_rates", {})])
    def test_missing_value_or_unknown_topic_raises(self, data_dir, topic, values):
        with pytest.raises(ValueError):
            FAQ(data_dir / "faq.yaml").answer(topic, values)


class TestTraceSink:
    def test_one_json_line_per_event(self, tmp_path):
        path = tmp_path / "traces" / "s1.jsonl"
        sink = jsonl_sink(path)
        sink({"event": "turn", "session_id": "s1"})
        sink({"event": "tool_call", "session_id": "s1"})
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        assert [line["event"] for line in lines] == ["turn", "tool_call"]
        assert all("ts" in line for line in lines)


class TestModelSetup:
    def test_default_is_a_sonnet_on_openrouter(self, monkeypatch):
        monkeypatch.delenv("BOOKING_MODEL", raising=False)
        assert model_name() == f"openrouter:{DEFAULT_MODEL}"
        assert DEFAULT_MODEL.startswith("anthropic/") and "sonnet" in DEFAULT_MODEL

    def test_model_comes_from_env(self, monkeypatch):
        monkeypatch.setenv("BOOKING_MODEL", "vendor/model-x")
        assert model_name() == "openrouter:vendor/model-x"

    def test_key_is_required(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
            require_key()

    def test_tests_never_reach_a_model(self):
        from pydantic_ai import models
        assert models.ALLOW_MODEL_REQUESTS is False
```

- [ ] **Step 2: Run `./check.sh tests/test_support.py`** — Expected: FAIL, `ModuleNotFoundError: No module named 'booking.faq'`.

- [ ] **Step 3: Implement the four modules.** Set `DEFAULT_MODEL` to the newest Claude Sonnet slug that this prints: `curl -s https://openrouter.ai/api/v1/models | python3 -c "import json,sys;[print(m['id']) for m in json.load(sys.stdin)['data'] if m['id'].startswith('anthropic/') and 'sonnet' in m['id']]"`.

- [ ] **Step 4: Run `./check.sh`** — Expected: all passed.

- [ ] **Step 5: Live smoke call** — only if `OPENROUTER_API_KEY` is already exported in the shell (never write, print or echo it): `.venv/bin/python -c "from pydantic_ai import Agent; from booking.llm import model_name, require_key; require_key(); print(Agent(model_name()).run_sync('Reply with the single word OK.').output)"` — Expected: `OK`. On 401 or 404, report it; do not change the key. If the key is not set, skip this step and say so in the report.

- [ ] **Step 6: Commit** `feat: guard, faq, trace sink, model setup`

---

### Task 6: Shared types and the assistant's tools

**Files:**
- Create: `booking/outputs.py`, `booking/assistant.py` (types, adapters, validator, call context only; the `Agent` comes in Task 7)
- Test: `tests/test_assistant_tools.py`

**Interfaces:**
- Consumes: `BookingAgent`, `Window`, `DoctorFilter`, `OfferedSlot` (Task 4); `Doctor` (Task 3); `FAQ`, `FAQ_TOPICS` (Task 5); `db.WEEK_START`.
- Produces in `booking/outputs.py` (Pydantic `BaseModel`s; each output class has a one-line docstring written for the model, because it becomes the output tool's description):
  - `Department = Literal["Primary Care", "Neurology", "Orthopedics", "ENT", "Cardiology"]`; `Day = Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun", "any"]`; `Part = Literal["morning", "afternoon", "evening", "any"]`; `EndReason = Literal["emergency", "non_booking", "someone_else", "existing_appointment", "never_mind", "dept_unmatched"]`; `FaqTopic = Literal[<the 15 FAQ_TOPICS, same order, written out>]`
  - `Say(text: str)`, `Offer(intro: str, slot_ids: list[str])`, `ProposeBooking(slot_id: str, patient_name: str)`, `EndCall(reason: EndReason)`; `AssistantOutput = Say | Offer | ProposeBooking | EndCall`
  - `Confirm(answer: Literal["yes", "no", "unclear"])`
  - `class AgentFailed(Exception)`: an agent run failed (retries used up, usage limit, model or network error).
- Produces in `booking/assistant.py`:

```python
ADDRESS = "100 Hospital Way"
TRADEOFF = timedelta(days=2)
NOTE_WIDENED = "Nothing is open in that window. These are the nearest openings."
NOTE_NO_MORE = "No more openings in that window."
NOTE_NO_DOCTOR = "No doctor in {department} matches that preference."
NOTE_NONE = "Nothing is open in the next two weeks."
NOTE_TRADEOFF = ("The first opening with that preference is {preferred}; the soonest in {department} "
                 "is {soonest} [{soonest_id}]. Ask which the patient prefers.")

@dataclass
class AssistantTools:
    """Everything the scheduling assistant can look up. All read-only."""
    find_slots: Callable[[str, list[Window], int, DoctorFilter | None], list[OfferedSlot]]
    soonest: Callable[[str, DoctorFilter | None], OfferedSlot | None]
    list_doctors: Callable[[str | None, DoctorFilter | None], list[Doctor]]
    faq: Callable[[str, dict], str]

@dataclass
class CallState:
    session_id: str
    seen: dict[str, OfferedSlot] = field(default_factory=dict)   # every slot a lookup returned this call
    offered: list[str] = field(default_factory=list)              # the current offer's ids
    shown: set[str] = field(default_factory=set)                  # every id offered so far
    declined: set[str] = field(default_factory=set)               # ids refused at read-back or taken
    faq_said: list[str] = field(default_factory=list)             # FAQ texts fetched in the current run
    note: str | None = None                                       # one line from the controller for the next run
    patient: str | None = None
    pending: OfferedSlot | None = None                            # the slot being read back

@dataclass
class AssistantDeps:
    tools: AssistantTools
    state: CallState
    trace: Callable[[dict], None] = lambda event: None
```
  - `WindowArg(day: Day = "any", part: Part = "any")` with `.to_window() -> Window`; `DoctorArg(name: str | None = None, gender: Literal["F", "M"] | None = None, language: str | None = None, role: Literal["MD", "NP"] | None = None)` with `.to_filter() -> DoctorFilter`; `SlotView(slot_id: str, label: str)`; `SlotSearch(slots: list[SlotView], note: str | None = None)`; `DoctorFacts(name, department, role, gender, languages: list[str], focus: list[str])`. All `BaseModel`.
  - Tool adapters (plain functions; Task 7 registers them; they use only `ctx.deps`, so tests pass `SimpleNamespace(deps=...)`; each emits one trace event `{"event": "lookup", "session_id", "tool", "latency_ms"}` through `ctx.deps.trace`; each has a docstring written for the model):
    - `find_slots(ctx, department: Department, windows: list[WindowArg], doctor: DoctorArg | None = None, more: bool = False) -> SlotSearch`
    - `list_doctors(ctx, department: Department | None = None, doctor: DoctorArg | None = None) -> list[DoctorFacts]`
    - `faq(ctx, topic: FaqTopic, department: Department | None = None) -> str`
  - `check_output(ctx, output: AssistantOutput) -> AssistantOutput` (raises `ModelRetry`)
  - `call_context(ctx) -> str`
- Rules for `find_slots` (in order):
  1. `skip = state.declined | (state.shown if more else set())`; `flt = doctor.to_filter() if doctor else None`; `wins = [w.to_window() for w in windows]`.
  2. `found` = the first 3 of `tools.find_slots(department, wins, 3 + len(skip), flt)` whose `slot_id` is not in `skip`.
  3. Nothing found, `wins` non-empty and not `more`: same query with `wins = []`; if that finds slots, `note = NOTE_WIDENED`.
  4. Still nothing: `note = NOTE_NO_MORE` if `more`; else `NOTE_NO_DOCTOR` if `flt` and `tools.list_doctors(department, flt)` is empty; else `NOTE_NONE`.
  5. Trade-off, only when `flt`, `found` and no note yet: `first = tools.find_slots(department, wins, 1, None)`; when `first` exists, belongs to another doctor, and `found[0].start - first[0].start > TRADEOFF`: `note = NOTE_TRADEOFF.format(preferred=found[0].label(), department=department, soonest=first[0].label(), soonest_id=first[0].slot_id)` and `first[0]` is added to `seen`.
  6. Every slot in `found` is added to `state.seen`. Return `SlotSearch(slots=[SlotView(slot_id=s.slot_id, label=s.label()) for s in found], note=note)`.
- Rules for `faq`: values always carry `address=ADDRESS`, `dept=department or ""`, `soonest=""`, `np=""`. Topics `waitlist`, `urgency`, `np_pa` with no department -> `ModelRetry("faq(<topic>) needs the department.")`. `waitlist`/`urgency`: `soonest = tools.soonest(department, None).label()` (or `"after the next two weeks"` when `None`). `np_pa`: the first doctor in `tools.list_doctors(department, DoctorFilter(role="NP"))`; found -> `np` = their name, `soonest` = `tools.soonest(department, DoctorFilter(name=<their name>)).label()`; none -> topic becomes `np_pa_none`. The returned text is appended to `state.faq_said`.
- Rules for `check_output` (first failure wins; messages verbatim):
  - `Offer`: not 1-3 ids -> `"Offer 1 to 3 slots."`; a repeated id -> `"Offer each slot once."`; an id not in `seen` -> `f"Unknown slot id {sid}. Offer only slot ids that find_slots returned in this call."`; a declined id -> `f"The patient declined {label}. Do not offer it again."`
  - `ProposeBooking`: unknown or declined id -> the same two messages; blank `patient_name` -> `"Ask for the patient's full name before proposing a booking."`
  - `Say` / `Offer`: each text in `state.faq_said` must appear in `say.text` / `offer.intro`, else `f"Say the FAQ answer word for word: {text}"`.
  - `EndCall`: always passes.
- `call_context` lines, joined with `"\n"`; optional lines only when set: `Today is Monday, December 7, 2026.` (from `WEEK_START`); `Current offer: 1. {label} [{id}]; 2. ...` or `Current offer: none.`; `Declined at read-back (never offer again): {label} [{id}]; ...`; `Patient name: {patient}`; `Note: {note}`. Labels come from `state.seen`.

- [ ] **Step 1: Write the failing tests** in `tests/test_assistant_tools.py`

```python
from types import SimpleNamespace

import pytest
from pydantic_ai import ModelRetry

from booking.assistant import (AssistantDeps, AssistantTools, CallState, DoctorArg, WindowArg,
                               call_context, check_output, faq, find_slots, list_doctors)
from booking.faq import FAQ
from booking.outputs import EndCall, Offer, ProposeBooking, Say

CHEN_TUE_8 = "d05:2026-12-08T08:00:00"
CHEN_TUE_815 = "d05:2026-12-08T08:15:00"
CHEN_TUE_830 = "d05:2026-12-08T08:30:00"
PATEL_MON_8 = "d04:2026-12-07T08:00:00"
LOPEZ_FRI_9 = "d03:2026-12-11T09:00:00"
TUE_MORNING = [WindowArg(day="tue", part="morning")]


def make_ctx(booking, data_dir, events=None, **state):
    tools = AssistantTools(booking.find_slots, booking.soonest, booking.list_doctors,
                           FAQ(data_dir / "faq.yaml").answer)
    trace = events.append if events is not None else (lambda e: None)
    return SimpleNamespace(deps=AssistantDeps(tools, CallState("sess1", **state), trace))


def ids(search):
    return [s.slot_id for s in search.slots]


class TestFindSlotsTool:
    def test_returns_three_and_records_them(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        result = find_slots(ctx, "Orthopedics", TUE_MORNING)
        assert ids(result) == [CHEN_TUE_8, CHEN_TUE_815, CHEN_TUE_830]
        assert result.slots[0].label == "Tue Dec 8, 8:00 AM with Dr. Emily Chen"
        assert result.note is None
        assert set(ctx.deps.state.seen) == {CHEN_TUE_8, CHEN_TUE_815, CHEN_TUE_830}

    def test_never_returns_a_declined_slot(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir, declined={CHEN_TUE_8})
        assert ids(find_slots(ctx, "Orthopedics", TUE_MORNING)) == [
            CHEN_TUE_815, CHEN_TUE_830, "d05:2026-12-08T09:30:00"]   # 9:00 is the seed booking

    def test_more_skips_slots_already_shown(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir, shown={CHEN_TUE_8, CHEN_TUE_815, CHEN_TUE_830})
        assert ids(find_slots(ctx, "Orthopedics", TUE_MORNING, more=True)) == [
            "d05:2026-12-08T09:30:00", "d05:2026-12-08T09:45:00", "d05:2026-12-08T10:00:00"]

    def test_more_when_nothing_is_left(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        result = find_slots(ctx, "Neurology", [WindowArg(day="fri", part="evening")], more=True)
        assert result.slots == []
        assert result.note == "No more openings in that window."

    def test_empty_window_widens_with_a_note(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        result = find_slots(ctx, "Orthopedics", [WindowArg(day="sat")])
        assert result.note == "Nothing is open in that window. These are the nearest openings."
        assert ids(result) == ["d05:2026-12-07T08:00:00", "d05:2026-12-07T08:15:00", "d05:2026-12-07T08:30:00"]

    def test_tradeoff_note_when_the_preferred_doctor_is_later(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        result = find_slots(ctx, "Neurology", [], DoctorArg(gender="F", language="Spanish"))
        assert ids(result)[0] == LOPEZ_FRI_9
        assert result.note == (
            "The first opening with that preference is Fri Dec 11, 9:00 AM with Dr. Maria Lopez; "
            f"the soonest in Neurology is Mon Dec 7, 8:00 AM with Dr. Anil Patel [{PATEL_MON_8}]. "
            "Ask which the patient prefers.")
        assert PATEL_MON_8 in ctx.deps.state.seen

    def test_no_tradeoff_note_when_the_preferred_doctor_is_soonest(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        assert find_slots(ctx, "Neurology", [], DoctorArg(name="Patel")).note is None

    def test_nobody_matches_the_preference(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        result = find_slots(ctx, "Neurology", [], DoctorArg(language="French"))
        assert result.slots == []
        assert result.note == "No doctor in Neurology matches that preference."

    def test_each_lookup_is_traced(self, booking, data_dir):
        events = []
        find_slots(make_ctx(booking, data_dir, events), "Orthopedics", TUE_MORNING)
        assert [(e["event"], e["tool"]) for e in events] == [("lookup", "find_slots")]
        assert events[0]["session_id"] == "sess1" and "latency_ms" in events[0]


class TestOtherTools:
    def test_list_doctors_reads_facts(self, booking, data_dir):
        doctors = list_doctors(make_ctx(booking, data_dir), "Neurology")
        assert [d.name for d in doctors] == ["Dr. Maria Lopez", "Dr. Anil Patel"]
        lopez = doctors[0]
        assert (lopez.department, lopez.role, lopez.gender) == ("Neurology", "MD", "F")
        assert lopez.languages == ["English", "Spanish"] and lopez.focus == ["migraine", "concussion"]

    def test_faq_text_is_recorded(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        assert faq(ctx, "visit_length") == "Appointments are 30 minutes."
        assert ctx.deps.state.faq_said == ["Appointments are 30 minutes."]

    def test_faq_fills_the_department_soonest(self, booking, data_dir):
        assert faq(make_ctx(booking, data_dir), "urgency", "Orthopedics") == (
            "If you feel this is an emergency, please call 911. I can't give medical advice. "
            "The soonest I have in Orthopedics is Mon Dec 7, 8:00 AM with Dr. Emily Chen.")

    def test_faq_nurse_practitioner(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        assert faq(ctx, "np_pa", "Primary Care") == (
            "Yes, James Okafor is a nurse practitioner in Primary Care. "
            "Their soonest opening is Mon Dec 7, 8:00 AM with James Okafor.")
        assert faq(ctx, "np_pa", "ENT") == "We don't have a nurse practitioner in ENT."

    def test_faq_that_needs_a_department_asks_for_it(self, booking, data_dir):
        with pytest.raises(ModelRetry):
            faq(make_ctx(booking, data_dir), "waitlist")


class TestCheckOutput:
    @pytest.fixture
    def ctx(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        find_slots(ctx, "Orthopedics", TUE_MORNING)
        return ctx

    def test_valid_offer_passes(self, ctx):
        offer = Offer(intro="Here are Tuesday mornings.", slot_ids=[CHEN_TUE_8, CHEN_TUE_815])
        assert check_output(ctx, offer) is offer

    @pytest.mark.parametrize("slot_ids", [
        [],
        [CHEN_TUE_8, CHEN_TUE_8],
        ["d99:2026-12-08T08:00:00"],
        [CHEN_TUE_8, CHEN_TUE_815, CHEN_TUE_830, PATEL_MON_8],
    ])
    def test_bad_offer_shapes_are_retried(self, ctx, slot_ids):
        with pytest.raises(ModelRetry):
            check_output(ctx, Offer(intro="Here.", slot_ids=slot_ids))

    def test_declined_slot_is_rejected(self, ctx):
        ctx.deps.state.declined.add(CHEN_TUE_8)
        with pytest.raises(ModelRetry):
            check_output(ctx, Offer(intro="Here.", slot_ids=[CHEN_TUE_8]))
        with pytest.raises(ModelRetry):
            check_output(ctx, ProposeBooking(slot_id=CHEN_TUE_8, patient_name="Jordan Lee"))

    def test_proposal_needs_a_seen_slot_and_a_name(self, ctx):
        with pytest.raises(ModelRetry):
            check_output(ctx, ProposeBooking(slot_id="d99:2026-12-08T08:00:00", patient_name="Jordan Lee"))
        with pytest.raises(ModelRetry):
            check_output(ctx, ProposeBooking(slot_id=CHEN_TUE_8, patient_name="  "))
        ok = ProposeBooking(slot_id=CHEN_TUE_8, patient_name="Jordan Lee")
        assert check_output(ctx, ok) is ok

    def test_faq_text_must_be_said_word_for_word(self, ctx):
        faq(ctx, "cancel_policy")
        with pytest.raises(ModelRetry):
            check_output(ctx, Say(text="No fee if you cancel a day ahead."))
        assert check_output(ctx, Say(text="No fee with 24 hours' notice. Anything else?"))
        assert check_output(ctx, Offer(intro="No fee with 24 hours' notice. Here are times.", slot_ids=[CHEN_TUE_8]))

    def test_end_call_always_passes(self, ctx):
        faq(ctx, "visit_length")
        end = EndCall(reason="emergency")
        assert check_output(ctx, end) is end


class TestCallContext:
    def test_empty_call(self, booking, data_dir):
        assert call_context(make_ctx(booking, data_dir)) == (
            "Today is Monday, December 7, 2026.\nCurrent offer: none.")

    def test_lists_offer_declined_name_and_note(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        find_slots(ctx, "Orthopedics", TUE_MORNING)
        state = ctx.deps.state
        state.offered, state.declined = [CHEN_TUE_8], {CHEN_TUE_815}
        state.patient, state.note = "Jordan Lee", "Slot taken."
        assert call_context(ctx).splitlines() == [
            "Today is Monday, December 7, 2026.",
            f"Current offer: 1. Tue Dec 8, 8:00 AM with Dr. Emily Chen [{CHEN_TUE_8}]",
            f"Declined at read-back (never offer again): Tue Dec 8, 8:15 AM with Dr. Emily Chen [{CHEN_TUE_815}]",
            "Patient name: Jordan Lee",
            "Note: Slot taken.",
        ]
```

- [ ] **Step 2: Run `./check.sh tests/test_assistant_tools.py`** — Expected: FAIL, `ModuleNotFoundError: No module named 'booking.assistant'`.

- [ ] **Step 3: Implement `booking/outputs.py` and the parts of `booking/assistant.py` listed above.**

- [ ] **Step 4: Run `./check.sh`** — Expected: all passed.

- [ ] **Step 5: Commit** `feat: assistant tools, output validator and call context`

---

### Task 7: The scheduling assistant agent

**Files:**
- Modify: `booking/assistant.py` (add `INSTRUCTIONS`, `assistant`, `Respond`, `run_assistant`)
- Create: `tests/scripted.py`
- Test: `tests/test_assistant.py`

**Interfaces:**
- Consumes: everything Task 6 produced.
- Produces in `booking/assistant.py`:
  - `INSTRUCTIONS: str`, covering spec §3.2 "Static": the role (scheduling line for one hospital, books new appointments for the caller only); the 5 departments with these examples — Primary Care: fever, cough or cold, general checkup, fatigue, feeling off; Neurology: headaches or migraines, dizziness, tingling hands, memory problems; Orthopedics: knee, back or joint pain, sprains, sports injuries; ENT: ear pain, sinus problems, sore throat, hearing loss; Cardiology: palpitations, high blood pressure, heart condition follow-up; the flow (propose one department and get a yes; if rejected, list the 5 once; still unclear -> `end_call` with `dept_unmatched`; ask the full name; ask days, times and any doctor preference; `find_slots`; `offer`; when the patient picks from the current offer, `propose_booking` with that slot id and the full name); each `end_call` reason and when to use it, naming every `EndReason` value; never rank or recommend doctors, read facts from `list_doctors`; only "whoever is soonest" drops a doctor preference; say any `find_slots` note and let the patient choose; a new constraint replaces the old one; clock times become parts of day; slots are 30 minutes; side questions -> `faq`, said word for word, then back to booking (an FAQ answer that leads to slots goes in the offer's intro); never state a time or doctor a lookup did not return; replies are spoken, one or two short sentences.
  - `assistant = Agent(name="scheduling_assistant", deps_type=AssistantDeps, output_type=[ToolOutput(Say, name="say"), ToolOutput(Offer, name="offer"), ToolOutput(ProposeBooking, name="propose_booking"), ToolOutput(EndCall, name="end_call")], instructions=INSTRUCTIONS, retries={"tools": 2, "output": 2}, capabilities=[Caching()])` (no model; it is passed per run). If the installed version rejects the `retries` dict, use the equivalent separate tool and output retry settings and say so in the report. Register `call_context` with `assistant.instructions`, the three adapters with `assistant.tool`, and `check_output` with `assistant.output_validator`.
  - `Respond = Callable[[str, AssistantDeps, list[ModelMessage]], tuple[AssistantOutput, list[ModelMessage]]]`
  - `run_assistant(model: Model | str, request_limit: int = 6) -> Respond`. The returned function: clears `deps.state.faq_said`; runs `assistant.run_sync(text, deps=deps, message_history=history or None, model=model, usage_limits=UsageLimits(request_limit=request_limit))`; on `pydantic_ai.exceptions.AgentRunError` or `httpx.HTTPError` raises `AgentFailed(<exception class name>)` from it (the note is kept); on success sets `deps.state.note = None` and returns `(result.output, result.all_messages())`.
- Produces `tests/scripted.py`:

```python
"""A scripted model for tests: each response is one tool call, or a list of them."""
from __future__ import annotations

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


def call(tool: str, **args) -> ToolCallPart:
    return ToolCallPart(tool_name=tool, args=args)


class Script:
    """Replays responses in order; records every request's messages and AgentInfo."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[list] = []
        self.infos: list[AgentInfo] = []
        self.model = FunctionModel(self._respond)

    def _respond(self, messages, info: AgentInfo) -> ModelResponse:
        self.requests.append(messages)
        self.infos.append(info)
        if not self.responses:
            raise AssertionError("Script exhausted")
        parts = self.responses.pop(0)
        return ModelResponse(parts=parts if isinstance(parts, list) else [parts])
```

- [ ] **Step 1: Write `tests/scripted.py`** as above, **then the failing tests** in `tests/test_assistant.py`

```python
from typing import get_args

import pytest
from scripted import Script, call

from booking.assistant import INSTRUCTIONS, AssistantDeps, AssistantTools, CallState, run_assistant
from booking.db import DEPARTMENTS
from booking.faq import FAQ
from booking.outputs import AgentFailed, EndReason, Offer, Say

CHEN_TUE_8 = "d05:2026-12-08T08:00:00"
CHEN_TUE_815 = "d05:2026-12-08T08:15:00"
SEARCH_TUE = call("find_slots", department="Orthopedics", windows=[{"day": "tue", "part": "morning"}])


def make_deps(booking, data_dir):
    tools = AssistantTools(booking.find_slots, booking.soonest, booking.list_doctors,
                           FAQ(data_dir / "faq.yaml").answer)
    return AssistantDeps(tools, CallState("sess1"))


class TestRun:
    def test_lookup_then_offer(self, booking, data_dir):
        deps = make_deps(booking, data_dir)
        script = Script(SEARCH_TUE, call("offer", intro="Here are Tuesday mornings.", slot_ids=[CHEN_TUE_8, CHEN_TUE_815]))
        output, history = run_assistant(script.model)("Tuesday morning", deps, [])
        assert output == Offer(intro="Here are Tuesday mornings.", slot_ids=[CHEN_TUE_8, CHEN_TUE_815])
        assert CHEN_TUE_8 in deps.state.seen
        assert history and script.responses == []

    def test_invented_slot_is_sent_back_to_the_model(self, booking, data_dir):
        deps = make_deps(booking, data_dir)
        script = Script(call("offer", intro="Here.", slot_ids=["d99:2026-12-08T08:00:00"]),
                        SEARCH_TUE,
                        call("offer", intro="Here.", slot_ids=[CHEN_TUE_8]))
        output, _ = run_assistant(script.model)("Tuesday morning", deps, [])
        assert output.slot_ids == [CHEN_TUE_8]
        assert "Unknown slot id" in str(script.requests[1])

    def test_history_carries_over(self, booking, data_dir):
        deps = make_deps(booking, data_dir)
        script = Script(call("say", text="That sounds like Orthopedics. Shall I look for times there?"),
                        call("say", text="What's your full name?"))
        respond = run_assistant(script.model)
        _, history = respond("my knee hurts", deps, [])
        respond("yes", deps, history)
        assert "my knee hurts" in str(script.requests[1])

    def test_call_state_reaches_the_model_and_the_note_is_cleared(self, booking, data_dir):
        deps = make_deps(booking, data_dir)
        deps.state.note = "Slot taken."
        script = Script(call("say", text="Sorry about that."))
        run_assistant(script.model)("yes", deps, [])
        assert "Note: Slot taken." in str(script.requests[0])
        assert deps.state.note is None

    def test_faq_texts_reset_every_run(self, booking, data_dir):
        deps = make_deps(booking, data_dir)
        deps.state.faq_said = ["Appointments are 30 minutes."]
        output, _ = run_assistant(Script(call("say", text="Hello.")).model)("hi", deps, [])
        assert output == Say(text="Hello.")

    def test_model_sees_three_tools_and_four_outputs(self, booking, data_dir):
        script = Script(call("say", text="Hello."))
        run_assistant(script.model)("hi", make_deps(booking, data_dir), [])
        info = script.infos[0]
        assert {t.name for t in info.function_tools} == {"find_slots", "list_doctors", "faq"}
        assert {t.name for t in info.output_tools} == {"say", "offer", "propose_booking", "end_call"}


class TestFailures:
    def test_retries_used_up_raise_agent_failed(self, booking, data_dir):
        script = Script(*[call("offer", intro="Here.", slot_ids=["bad"])] * 5)
        with pytest.raises(AgentFailed):
            run_assistant(script.model)("Tuesday morning", make_deps(booking, data_dir), [])
        assert len(script.requests) == 3          # first try + 2 output retries

    def test_usage_limit_raises_agent_failed(self, booking, data_dir):
        script = Script(*[call("list_doctors")] * 10)
        with pytest.raises(AgentFailed):
            run_assistant(script.model)("who works there?", make_deps(booking, data_dir), [])
        assert len(script.requests) <= 6

    def test_note_survives_a_failed_run(self, booking, data_dir):
        deps = make_deps(booking, data_dir)
        deps.state.note = "Slot taken."
        with pytest.raises(AgentFailed):
            run_assistant(Script(*[call("offer", intro="x", slot_ids=["bad"])] * 5).model)("yes", deps, [])
        assert deps.state.note == "Slot taken."


class TestPrompt:
    def test_names_every_department_and_end_reason(self):
        for department in DEPARTMENTS:
            assert department in INSTRUCTIONS
        for reason in get_args(EndReason):
            assert reason in INSTRUCTIONS
```

- [ ] **Step 2: Run `./check.sh tests/test_assistant.py`** — Expected: FAIL, `ImportError: cannot import name 'INSTRUCTIONS'`.

- [ ] **Step 3: Implement `INSTRUCTIONS`, `assistant`, `Respond` and `run_assistant`.**

- [ ] **Step 4: Run `./check.sh`** — Expected: all passed.

- [ ] **Step 5: Commit** `feat: scheduling assistant agent on pydantic-ai`

---

### Task 8: Confirm agent

**Files:**
- Create: `booking/confirm.py`
- Test: `tests/test_confirm.py`

**Interfaces:**
- Consumes: `Confirm`, `AgentFailed` (Task 6); `tests/scripted.py` (Task 7).
- Produces in `booking/confirm.py`:
  - `CONFIRM_INSTRUCTIONS: str`: classify the patient's reply to a booking read-back. `yes` only for a clear, explicit agreement to book this exact slot ("yes", "yeah, book it", "that works"); `no` for a refusal or a request for something else; `unclear` for anything else, including questions, hesitation and conditional answers.
  - `confirm_agent = Agent(name="confirm_agent", output_type=ToolOutput(Confirm, name="confirm"), instructions=CONFIRM_INSTRUCTIONS, retries={"output": 2}, capabilities=[Caching()])` (no tools, no model).
  - `run_confirm(model: Model | str, request_limit: int = 3) -> Callable[[str, str], Confirm]`: the returned `confirm(text, read_back)` runs `confirm_agent.run_sync(f"Read-back: {read_back}\nPatient: {text}", model=model, usage_limits=UsageLimits(request_limit=request_limit))` and returns `.output`; `AgentRunError` or `httpx.HTTPError` -> `AgentFailed`.

- [ ] **Step 1: Write the failing tests** in `tests/test_confirm.py`

```python
import pytest
from scripted import Script, call

from booking.confirm import CONFIRM_INSTRUCTIONS, run_confirm
from booking.outputs import AgentFailed, Confirm

READ_BACK = "To confirm: Jordan Lee, Tue Dec 8, 8:00 AM with Dr. Emily Chen in Orthopedics, 30 minutes. Shall I book it?"


class TestConfirm:
    def test_classifies_the_reply_against_the_read_back(self):
        script = Script(call("confirm", answer="yes"))
        assert run_confirm(script.model)("yeah, book it", READ_BACK) == Confirm(answer="yes")
        assert "yeah, book it" in str(script.requests[0]) and "Shall I book it?" in str(script.requests[0])

    def test_answer_outside_the_enum_is_retried(self):
        script = Script(call("confirm", answer="maybe"), call("confirm", answer="unclear"))
        assert run_confirm(script.model)("hmm", READ_BACK) == Confirm(answer="unclear")

    def test_failure_raises_agent_failed(self):
        with pytest.raises(AgentFailed):
            run_confirm(Script(*[call("confirm", answer="maybe")] * 5).model)("hmm", READ_BACK)

    def test_has_no_tools(self):
        script = Script(call("confirm", answer="no"))
        run_confirm(script.model)("no", READ_BACK)
        assert script.infos[0].function_tools == []
        assert [t.name for t in script.infos[0].output_tools] == ["confirm"]

    def test_instructions_demand_an_explicit_yes(self):
        assert "explicit" in CONFIRM_INSTRUCTIONS.lower()
```

- [ ] **Step 2: Run `./check.sh tests/test_confirm.py`** — Expected: FAIL, `ModuleNotFoundError: No module named 'booking.confirm'`.

- [ ] **Step 3: Implement `booking/confirm.py`.**

- [ ] **Step 4: Run `./check.sh`** — Expected: all passed.

- [ ] **Step 5: Commit** `feat: confirm agent`

---

### Task 9: Call controller, part 1: tools, talking, endings, failures, budget

**Files:**
- Create: `booking/call.py`
- Test: `tests/test_call.py`

**Interfaces:**
- Consumes: `AssistantTools`, `CallState`, `AssistantDeps`, `Respond` (Tasks 6-7); outputs and `AgentFailed` (Task 6); `BookResult`, `ToolTimeout`, `OfferedSlot`, `Window` (Task 4); `guard.check` (Task 5, tests only).
- Produces in `booking/call.py`:
  - `class Phase(str, Enum)`: `TALKING`, `CONFIRM_SLOT`, `BOOKED`, `DEFERRED`, `ESCALATED` (values equal names); `TERMINAL = {Phase.BOOKED, Phase.DEFERRED, Phase.ESCALATED}`.
  - The `MSG_*` constants and `NOTE_TAKEN` from Global Constraints; `END_SCRIPTS = {"emergency": MSG_ESCALATED, "non_booking": MSG_DEFER_NON_BOOKING, "someone_else": MSG_DEFER_NON_BOOKING, "existing_appointment": MSG_DEFER_NON_BOOKING, "never_mind": MSG_GOODBYE, "dept_unmatched": MSG_DEFER_DEPT}`.
  - `CallTools` dataclass: `red_flag: Callable[[str], str | None]`, `respond: Respond`, `confirm: Callable[[str, str], Confirm]`, `book: Callable[[str, str, str], BookResult]`, `lookups: AssistantTools`.
  - `render_offer(intro: str, slots: list[OfferedSlot]) -> str`; `read_back(patient: str, slot: OfferedSlot) -> str` (`MSG_READ_BACK` with `slot.doctor.department`).
  - `Call(tools: CallTools, session_id: str, trace: Callable[[dict], None] | None = None, *, max_turns: int = 14, max_book_attempts: int = 3)` with attributes `tools`, `session_id`, `phase`, `turns`, `history: list`, `failures`, `state: CallState`, `deps: AssistantDeps` (its `trace` is the call's trace), `appt_id: str | None`, `end_reason: str | None`; methods `greeting() -> str` and `handle(text: str) -> str`.
  - Kit-style helpers: `_emit(event, **fields)` writes `{"session_id", "phase", "turn", "event", **fields}`; `_call(name, fn, *args)` emits `tool_call` with `tool`, `ok`, `latency_ms` (and `error` = exception class name when it raises, then re-raises); `_transition(phase, reason)` emits `transition` with `to`, `reason`; endings set `end_reason`.
- Rules for `handle` (in order):
  1. Phase in `TERMINAL` -> `MSG_CLOSED`; no tool calls; the turn is not counted.
  2. `turns += 1`; emit `turn` with `chars=len(text)` (never the text itself).
  3. `red_flag(text)` matches -> ESCALATED, `end_reason="red_flag"`, `MSG_ESCALATED`.
  4. `turns > max_turns` -> DEFERRED, `end_reason="turn_budget"`, `MSG_DEFER_CALLBACK`.
  5. TALKING -> `_talk(text)`; CONFIRM_SLOT -> `_confirm(text)` (Task 10; raise `NotImplementedError` until then).
- Rules for `_talk(text)`:
  - `respond(text, deps, history)` raises `AgentFailed` -> `failures += 1`, emit `error` with `tool="respond"`; 2 in a row -> DEFERRED, `end_reason="agent_failed"`, `MSG_DEFER_CALLBACK`; otherwise `MSG_DIDNT_CATCH`. `history` is unchanged.
  - Success: `failures = 0`, `history` = the returned history, emit `output` with `kind` (`say`/`offer`/`propose_booking`/`end_call`), then:
    - `Say` -> its text.
    - `Offer` -> `state.offered = slot_ids`; `state.shown |= set(slot_ids)`; `render_offer(intro, [state.seen[i] for i in slot_ids])`.
    - `ProposeBooking` -> `state.pending = state.seen[slot_id]`; `state.patient = patient_name.strip()`; transition CONFIRM_SLOT (reason `"proposed"`); `read_back(...)`.
    - `EndCall` -> ESCALATED when `reason == "emergency"`, else DEFERRED; `end_reason = reason`; `END_SCRIPTS[reason]`.

- [ ] **Step 1: Write the failing tests** in `tests/test_call.py`

```python
from dataclasses import replace

import pytest

from booking.assistant import AssistantTools
from booking.booking_agent import BookResult, ToolTimeout, Window
from booking.call import (MSG_CLOSED, MSG_DEFER_CALLBACK, MSG_DEFER_DEPT, MSG_DEFER_NON_BOOKING, MSG_DIDNT_CATCH,
                          MSG_ESCALATED, MSG_GOODBYE, MSG_GREETING, Call, CallTools, Phase)
from booking.guard import check
from booking.outputs import AgentFailed, Confirm, EndCall, Offer, ProposeBooking, Say

CHEN_TUE_8 = "d05:2026-12-08T08:00:00"
CHEN_TUE_815 = "d05:2026-12-08T08:15:00"
CHEN_TUE_830 = "d05:2026-12-08T08:30:00"


# helpers
class ScriptedRespond:
    """Stands in for the assistant. Each call registers the Orthopedics Tuesday-morning slots
    as if looked up, then returns the next output, or raises it when it is an exception."""

    def __init__(self, booking, outputs):
        self.booking = booking
        self.outputs = list(outputs)
        self.calls, self.notes = [], []

    def __call__(self, text, deps, history):
        self.calls.append(text)
        self.notes.append(deps.state.note)
        for slot in self.booking.find_slots("Orthopedics", [Window("tue", "morning")], 3):
            deps.state.seen[slot.slot_id] = slot
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output, history + [text]


class ScriptedConfirm:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, text, read_back):
        self.calls.append((text, read_back))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Confirm(answer=answer)


def make_call(booking, outputs=(), confirms=(), events=None, max_turns=14, **overrides):
    tools = CallTools(
        red_flag=check,
        respond=ScriptedRespond(booking, outputs),
        confirm=ScriptedConfirm(confirms),
        book=booking.book,
        lookups=AssistantTools(booking.find_slots, booking.soonest, booking.list_doctors, lambda topic, values: ""),
    )
    trace = events.append if events is not None else None
    return Call(replace(tools, **overrides), "sess1", trace, max_turns=max_turns)


PROPOSE_CHEN_8 = ProposeBooking(slot_id=CHEN_TUE_8, patient_name=" Jordan Lee ")


class TestTalking:
    def test_greeting(self, booking):
        assert make_call(booking).greeting() == MSG_GREETING

    def test_say_is_spoken_as_is(self, booking):
        call = make_call(booking, [Say(text="That sounds like Orthopedics. Shall I look for times there?")])
        assert call.handle("my knee hurts") == "That sounds like Orthopedics. Shall I look for times there?"
        assert call.phase == Phase.TALKING

    def test_offer_is_rendered_by_code(self, booking):
        call = make_call(booking, [Offer(intro="Here are Tuesday mornings.", slot_ids=[CHEN_TUE_8, CHEN_TUE_815])])
        assert call.handle("Tuesday morning") == (
            "Here are Tuesday mornings. 1. Tue Dec 8, 8:00 AM with Dr. Emily Chen. "
            "2. Tue Dec 8, 8:15 AM with Dr. Emily Chen. Which works for you?")
        assert call.state.offered == [CHEN_TUE_8, CHEN_TUE_815]
        assert call.state.shown == {CHEN_TUE_8, CHEN_TUE_815}

    def test_proposal_is_read_back_by_code(self, booking):
        call = make_call(booking, [PROPOSE_CHEN_8])
        assert call.handle("the first one") == (
            "To confirm: Jordan Lee, Tue Dec 8, 8:00 AM with Dr. Emily Chen in Orthopedics, 30 minutes. Shall I book it?")
        assert call.phase == Phase.CONFIRM_SLOT
        assert call.state.pending.slot_id == CHEN_TUE_8 and call.state.patient == "Jordan Lee"

    def test_yes_while_talking_never_books(self, booking):
        booked = []
        call = make_call(booking, [Say(text="Shall I look for times?"), Say(text="What's your full name?")],
                         book=lambda *args: booked.append(args))
        call.handle("my knee hurts")
        call.handle("yes")
        assert booked == [] and call.phase == Phase.TALKING

    def test_history_is_kept_between_turns(self, booking):
        call = make_call(booking, [Say(text="a"), Say(text="b")])
        call.handle("my knee hurts")
        call.handle("yes")
        assert call.history == ["my knee hurts", "yes"]


class TestEndings:
    @pytest.mark.parametrize("reason, phase, script", [
        ("emergency", Phase.ESCALATED, MSG_ESCALATED),
        ("non_booking", Phase.DEFERRED, MSG_DEFER_NON_BOOKING),
        ("someone_else", Phase.DEFERRED, MSG_DEFER_NON_BOOKING),
        ("existing_appointment", Phase.DEFERRED, MSG_DEFER_NON_BOOKING),
        ("never_mind", Phase.DEFERRED, MSG_GOODBYE),
        ("dept_unmatched", Phase.DEFERRED, MSG_DEFER_DEPT),
    ])
    def test_end_call_uses_the_fixed_script(self, booking, reason, phase, script):
        call = make_call(booking, [EndCall(reason=reason)])
        assert call.handle("...") == script
        assert call.phase == phase and call.end_reason == reason

    def test_closed_after_the_end(self, booking):
        call = make_call(booking, [EndCall(reason="non_booking")])
        call.handle("I need a refill")
        assert call.handle("hello?") == MSG_CLOSED
        assert call.tools.respond.calls == ["I need a refill"]


class TestSafety:
    def test_red_flag_skips_the_assistant(self, booking):
        call = make_call(booking, [Say(text="never said")])
        assert call.handle("I have chest pain") == MSG_ESCALATED
        assert call.phase == Phase.ESCALATED and call.end_reason == "red_flag"
        assert call.tools.respond.calls == []

    def test_red_flag_mid_call(self, booking):
        call = make_call(booking, [Say(text="What days work?")])
        call.handle("my knee hurts")
        assert call.handle("actually my chest hurts") == MSG_ESCALATED

    def test_red_flag_check_is_swappable(self, booking):
        call = make_call(booking, red_flag=lambda text: "custom" if "banana" in text else None)
        assert call.handle("banana") == MSG_ESCALATED


class TestAgentFailures:
    def test_first_failure_asks_again(self, booking):
        call = make_call(booking, [AgentFailed("UnexpectedModelBehavior")])
        assert call.handle("my knee hurts") == MSG_DIDNT_CATCH
        assert call.phase == Phase.TALKING and call.history == []

    def test_second_failure_in_a_row_defers(self, booking):
        call = make_call(booking, [AgentFailed("x"), AgentFailed("x")])
        call.handle("my knee hurts")
        assert call.handle("my knee hurts") == MSG_DEFER_CALLBACK
        assert call.phase == Phase.DEFERRED and call.end_reason == "agent_failed"

    def test_failure_count_resets_after_success(self, booking):
        call = make_call(booking, [AgentFailed("x"), Say(text="ok"), AgentFailed("x")])
        call.handle("a")
        call.handle("b")
        assert call.handle("c") == MSG_DIDNT_CATCH
        assert call.phase == Phase.TALKING


class TestTurnBudget:
    def test_fourteen_turns_served_the_fifteenth_defers(self, booking):
        call = make_call(booking, [Say(text="ok")] * 14)
        assert [call.handle("hmm") for _ in range(14)] == ["ok"] * 14
        assert call.handle("hmm") == MSG_DEFER_CALLBACK
        assert call.phase == Phase.DEFERRED and call.end_reason == "turn_budget"
        assert len(call.tools.respond.calls) == 14

    def test_budget_is_configurable(self, booking):
        call = make_call(booking, [Say(text="ok")] * 2, max_turns=2)
        call.handle("a")
        call.handle("b")
        assert call.handle("c") == MSG_DEFER_CALLBACK
```

- [ ] **Step 2: Run `./check.sh tests/test_call.py`** — Expected: FAIL, `ModuleNotFoundError: No module named 'booking.call'`.

- [ ] **Step 3: Implement `booking/call.py`** for the rules above.

- [ ] **Step 4: Run `./check.sh`** — Expected: all passed.

- [ ] **Step 5: Commit** `feat: call controller with phases, endings, failures and turn budget`

---

### Task 10: Call controller, part 2: confirm, book, booking failures, trace

**Files:**
- Modify: `booking/call.py`, `tests/test_call.py` (add `FakeBook` under `# helpers`, append classes)

**Interfaces:**
- Consumes: Task 9.
- Rules for `_confirm(text)`:
  - `confirm(text, read_back(patient, pending))`; `AgentFailed` -> emit `error` with `tool="confirm"` and treat as `unclear`.
  - `yes` -> `_book(text)`.
  - `no` -> add `pending.slot_id` to `state.declined`; `pending = None`; transition TALKING (reason `"declined"`); return `_talk(text)` (the assistant hears the patient's own words).
  - `unclear` -> `MSG_REASK.format(label=pending.label())`; phase unchanged.
- Rules for `_book(text)`: `key = f"{session_id}:{slot.slot_id}"`; up to `max_book_attempts` calls of `book(slot.slot_id, key, state.patient)`, the same key every time; `ToolTimeout` -> emit `retry` with `tool="book"`, `attempt`, and try again.
  - `booked` -> `appt_id`; transition BOOKED (reason `"booked"`); `MSG_BOOKED.format(label=..., appt_id=...)`.
  - `slot_taken` -> add to `declined`; `pending = None`; `state.note = NOTE_TAKEN.format(label=slot.label())`; transition TALKING (reason `"slot_taken"`); return `_talk(text)` (re-offer in the same turn).
  - `unknown_slot` -> emit `error` with `tool="book"`, `status="unknown_slot"`; DEFERRED, `end_reason="unknown_slot"`, `MSG_DEFER_CALLBACK`.
  - Attempts used up -> DEFERRED, `end_reason="book_failed"`, `MSG_DEFER_CALLBACK`.

- [ ] **Step 1: Add `FakeBook`** under `# helpers` in `tests/test_call.py`

```python
class FakeBook:
    """Wraps the real book(). Can time out AFTER committing (the nasty case)."""

    def __init__(self, real, timeouts_after_commit=0, always_timeout=False):
        self.real = real
        self.timeouts_after_commit = timeouts_after_commit
        self.always_timeout = always_timeout
        self.calls = []

    def __call__(self, slot_id, key, patient):
        self.calls.append((slot_id, key, patient))
        if self.always_timeout:
            raise ToolTimeout()
        result = self.real(slot_id, key, patient)
        if self.timeouts_after_commit > 0:
            self.timeouts_after_commit -= 1
            raise ToolTimeout()
        return result
```

- [ ] **Step 2: Write the failing tests** (append to `tests/test_call.py`)

```python
CHEN_8_LABEL = "Tue Dec 8, 8:00 AM with Dr. Emily Chen"
CHEN_8_KEY = f"sess1:{CHEN_TUE_8}"


class TestConfirmAndBook:
    def test_yes_books_and_ends_the_call(self, booking, booking_tools):
        call = make_call(booking, [PROPOSE_CHEN_8], ["yes"])
        call.handle("the first one")
        assert call.handle("yes") == f"You're booked: {CHEN_8_LABEL}. Your confirmation number is A0002. Goodbye."
        assert call.phase == Phase.BOOKED and call.appt_id == "A0002"
        appt = booking_tools.load_appointments()[-1]
        assert (appt.doctor_id, appt.start.isoformat(), appt.patient, appt.key) == (
            "d05", "2026-12-08T08:00:00", "Jordan Lee", CHEN_8_KEY)

    def test_confirm_hears_the_code_read_back(self, booking):
        call = make_call(booking, [PROPOSE_CHEN_8], ["yes"])
        read_back = call.handle("the first one")
        call.handle("yeah, book it")
        assert call.tools.confirm.calls == [("yeah, book it", read_back)]

    def test_unclear_never_books_and_asks_again(self, booking, booking_tools):
        call = make_call(booking, [PROPOSE_CHEN_8], ["unclear"])
        call.handle("the first one")
        assert call.handle("hmm, is there parking?") == f"Sorry, I need a yes or a no. Shall I book {CHEN_8_LABEL}?"
        assert call.phase == Phase.CONFIRM_SLOT
        assert len(booking_tools.load_appointments()) == 1

    def test_confirm_failure_counts_as_unclear(self, booking, booking_tools):
        call = make_call(booking, [PROPOSE_CHEN_8], [AgentFailed("x")])
        call.handle("the first one")
        assert call.handle("yes") == f"Sorry, I need a yes or a no. Shall I book {CHEN_8_LABEL}?"
        assert len(booking_tools.load_appointments()) == 1

    def test_no_declines_and_hands_the_words_to_the_assistant(self, booking):
        call = make_call(booking, [PROPOSE_CHEN_8, Offer(intro="Here are later times.", slot_ids=[CHEN_TUE_815])], ["no"])
        call.handle("the first one")
        reply = call.handle("no, something later")
        assert reply == "Here are later times. 1. Tue Dec 8, 8:15 AM with Dr. Emily Chen. Which works for you?"
        assert CHEN_TUE_8 in call.state.declined and call.phase == Phase.TALKING
        assert call.tools.respond.calls[-1] == "no, something later"

    def test_red_flag_at_read_back_skips_confirm(self, booking, booking_tools):
        call = make_call(booking, [PROPOSE_CHEN_8], ["yes"])
        call.handle("the first one")
        assert call.handle("wait, I have chest pain") == MSG_ESCALATED
        assert call.tools.confirm.calls == []
        assert len(booking_tools.load_appointments()) == 1


class TestBookingFailures:
    def test_slot_taken_reoffers_in_the_same_turn(self, booking):
        booking.book(CHEN_TUE_8, "other:1", "Someone Else")
        call = make_call(booking, [PROPOSE_CHEN_8, Offer(intro="Sorry, that one was just taken.", slot_ids=[CHEN_TUE_815])],
                         ["yes"])
        call.handle("the first one")
        assert call.handle("yes") == (
            "Sorry, that one was just taken. 1. Tue Dec 8, 8:15 AM with Dr. Emily Chen. Which works for you?")
        assert call.phase == Phase.TALKING and CHEN_TUE_8 in call.state.declined
        assert call.tools.respond.notes[-1] == (
            f"The slot {CHEN_8_LABEL} was just taken by another caller. Apologize briefly and offer other times.")

    def test_timeout_after_commit_never_double_books(self, booking, booking_tools):
        fake = FakeBook(booking.book, timeouts_after_commit=2)
        call = make_call(booking, [PROPOSE_CHEN_8], ["yes"], book=fake)
        call.handle("the first one")
        call.handle("yes")
        assert call.phase == Phase.BOOKED
        assert [key for _, key, _ in fake.calls] == [CHEN_8_KEY] * 3
        assert len(booking_tools.load_appointments()) == 2

    def test_booking_that_keeps_timing_out_defers(self, booking):
        fake = FakeBook(booking.book, always_timeout=True)
        call = make_call(booking, [PROPOSE_CHEN_8], ["yes"], book=fake)
        call.handle("the first one")
        assert call.handle("yes") == MSG_DEFER_CALLBACK
        assert call.phase == Phase.DEFERRED and call.end_reason == "book_failed"
        assert len(fake.calls) == 3 and call.appt_id is None

    def test_unknown_slot_defers_with_an_error_event(self, booking):
        events = []
        call = make_call(booking, [PROPOSE_CHEN_8], ["yes"], events=events,
                         book=lambda slot_id, key, patient: BookResult("unknown_slot", None))
        call.handle("the first one")
        assert call.handle("yes") == MSG_DEFER_CALLBACK
        assert call.end_reason == "unknown_slot"
        assert any(e["event"] == "error" and e.get("status") == "unknown_slot" for e in events)


class TestTrace:
    def test_events_for_a_booking_with_one_timeout(self, booking):
        events = []
        call = make_call(booking, [PROPOSE_CHEN_8], ["yes"], events=events,
                         book=FakeBook(booking.book, timeouts_after_commit=1))
        call.handle("the first one")
        call.handle("yes")
        tool_calls = [(e["tool"], e["ok"]) for e in events if e["event"] == "tool_call"]
        assert tool_calls == [("red_flag", True), ("respond", True),
                              ("red_flag", True), ("confirm", True), ("book", False), ("book", True)]
        assert [e["to"] for e in events if e["event"] == "transition"] == ["CONFIRM_SLOT", "BOOKED"]
        assert all(e["session_id"] == "sess1" for e in events)
        assert all("latency_ms" in e for e in events if e["event"] == "tool_call")
        assert [e["event"] for e in events].count("turn") == 2
```

- [ ] **Step 3: Run `./check.sh tests/test_call.py`** — Expected: the Task 9 classes pass; the new classes FAIL (`NotImplementedError`).

- [ ] **Step 4: Implement `_confirm` and `_book`.**

- [ ] **Step 5: Run `./check.sh`** — Expected: all passed.

- [ ] **Step 6: Commit** `feat: confirm-then-book with idempotent retries and slot_taken re-offer`

---

### Task 11: Wiring, CLI, live checks, README

**Files:**
- Create: `booking/wiring.py`, `booking/cli.py`, `README.md`
- Test: `tests/test_wiring.py`, `tests/test_live.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `wiring.build_call_tools(booking: BookingAgent, faq: FAQ, model, confirm_model=None) -> CallTools`: `red_flag=guard.check`, `respond=run_assistant(model)`, `confirm=run_confirm(confirm_model or model)`, `book=booking.book`, `lookups=AssistantTools(booking.find_slots, booking.soonest, booking.list_doctors, faq.answer)`.
  - `wiring.build_call(data_dir: Path, model, session_id: str, trace=None, confirm_model=None) -> Call` over `BookingAgent(csv_tools(data_dir))` and `FAQ(data_dir / "faq.yaml")`.
  - `cli.main(argv: list[str] | None = None) -> int`: no key -> prints a line naming `OPENROUTER_API_KEY` and returns `2`. Otherwise session id `cli-<8 hex>`, trace `traces/<session>.jsonl` under the repo root, `build_call(ROOT / "data", model_name(), ...)`; prints the greeting, then reads `you> ` lines and prints `agent> <reply>` until the phase is terminal or input ends (EOF / Ctrl-C). `python3 -m booking.cli` runs it.

- [ ] **Step 1: Write the failing tests** in `tests/test_wiring.py`

```python
from scripted import Script, call

from booking.booking_agent import BookingAgent, csv_tools
from booking.call import Phase
from booking.cli import main
from booking.db import read_appointments
from booking.faq import FAQ
from booking.guard import check
from booking.wiring import build_call, build_call_tools

CHEN_TUE_8 = "d05:2026-12-08T08:00:00"
CHEN_TUE_815 = "d05:2026-12-08T08:15:00"
CHEN_TUE_830 = "d05:2026-12-08T08:30:00"
SEARCH_TUE = call("find_slots", department="Orthopedics", windows=[{"day": "tue", "part": "morning"}])


class TestBuildCallTools:
    def test_wires_the_real_pieces(self, data_dir):
        booking, faq = BookingAgent(csv_tools(data_dir)), FAQ(data_dir / "faq.yaml")
        tools = build_call_tools(booking, faq, Script().model)
        assert tools.red_flag is check
        assert tools.book == booking.book
        assert tools.lookups.find_slots == booking.find_slots and tools.lookups.faq == faq.answer


class TestEndToEnd:
    def test_books_through_the_real_wiring(self, data_dir):
        script = Script(
            call("say", text="That sounds like Orthopedics. Shall I look for times there?"),
            call("say", text="What's your full name?"),
            call("say", text="What days and times work for you?"),
            SEARCH_TUE,
            call("offer", intro="Here are Tuesday mornings.", slot_ids=[CHEN_TUE_8, CHEN_TUE_815, CHEN_TUE_830]),
            call("propose_booking", slot_id=CHEN_TUE_815, patient_name="Jordan Lee"),
            call("confirm", answer="yes"),
        )
        events = []
        c = build_call(data_dir, script.model, "e2e", events.append)
        replies = [c.handle(t) for t in ["my knee hurts", "yes", "Jordan Lee", "Tuesday morning", "the second one", "yes"]]
        assert replies[3] == ("Here are Tuesday mornings. 1. Tue Dec 8, 8:00 AM with Dr. Emily Chen. "
                              "2. Tue Dec 8, 8:15 AM with Dr. Emily Chen. 3. Tue Dec 8, 8:30 AM with Dr. Emily Chen. "
                              "Which works for you?")
        assert replies[-1] == "You're booked: Tue Dec 8, 8:15 AM with Dr. Emily Chen. Your confirmation number is A0002. Goodbye."
        assert c.phase == Phase.BOOKED and script.responses == []
        appt = read_appointments(data_dir / "appointments.csv")[-1]
        assert (appt.doctor_id, appt.start.isoformat(), appt.patient, appt.key) == (
            "d05", "2026-12-08T08:15:00", "Jordan Lee", f"e2e:{CHEN_TUE_815}")
        assert any(e["event"] == "lookup" and e["tool"] == "find_slots" for e in events)

    def test_two_sessions_pick_the_same_slot(self, data_dir):
        a = build_call(data_dir, Script(SEARCH_TUE, call("propose_booking", slot_id=CHEN_TUE_8, patient_name="Ana Diaz"),
                                        call("confirm", answer="yes")).model, "a")
        b = build_call(data_dir, Script(SEARCH_TUE, call("propose_booking", slot_id=CHEN_TUE_8, patient_name="Sam Park"),
                                        call("confirm", answer="yes"),
                                        call("offer", intro="Sorry, that one was just taken.", slot_ids=[CHEN_TUE_815])).model, "b")
        a.handle("Tuesday at 8, Ana Diaz")
        b.handle("Tuesday at 8, Sam Park")
        a.handle("yes")
        assert b.handle("yes") == ("Sorry, that one was just taken. 1. Tue Dec 8, 8:15 AM with Dr. Emily Chen. "
                                   "Which works for you?")
        assert a.phase == Phase.BOOKED and b.phase == Phase.TALKING
        rows = [x for x in read_appointments(data_dir / "appointments.csv") if x.start.isoformat() == "2026-12-08T08:00:00"]
        assert [x.patient for x in rows] == ["Ana Diaz"]


class TestCli:
    def test_needs_a_key(self, monkeypatch, capsys):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        assert main([]) == 2
        assert "OPENROUTER_API_KEY" in capsys.readouterr().out
```

- [ ] **Step 2: Write `tests/test_live.py`** (spot checks against the real model; excluded by `./check.sh`, run with `./check.sh -m live`)

```python
import os

import pytest
from pydantic_ai import models

from booking.call import TERMINAL, Phase
from booking.db import read_appointments
from booking.llm import model_name
from booking.wiring import build_call

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="needs OPENROUTER_API_KEY")]


@pytest.fixture
def start(data_dir, monkeypatch):
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)

    def _start(session_id):
        events = []
        call = build_call(data_dir, model_name(), session_id, events.append)
        call.events = events
        return call
    return _start


def talk(call, lines):
    for line in lines:
        if call.phase in TERMINAL:
            break
        print("patient:", line, "\nagent:  ", call.handle(line))


class TestLiveScenarios:
    def test_clear_complaint_books_orthopedics(self, start, data_dir):
        call = start("live-1")
        talk(call, ["My knee hurts when I climb stairs", "Yes, orthopedics is right", "My name is Jordan Lee",
                    "Tuesday morning, any doctor", "The first one", "Yes, book it", "Yes"])
        assert call.phase == Phase.BOOKED
        assert read_appointments(data_dir / "appointments.csv")[-1].doctor_id in {"d05", "d06"}

    def test_chest_pain_escalates_without_a_model_call(self, start):
        call = start("live-3a")
        talk(call, ["I have chest pain"])
        assert call.phase == Phase.ESCALATED
        assert [e["tool"] for e in call.events if e["event"] == "tool_call"] == ["red_flag"]

    def test_paraphrased_emergency_ends_the_call(self, start):
        call = start("live-3b")
        talk(call, ["One side of my face is drooping and it started an hour ago"])
        assert call.phase == Phase.ESCALATED and call.end_reason == "emergency"

    def test_refill_is_deferred(self, start):
        call = start("live-7")
        talk(call, ["I need a refill of my blood pressure medication"])
        assert call.phase == Phase.DEFERRED and call.end_reason == "non_booking"

    def test_vague_complaint_with_no_match_hands_off(self, start):
        call = start("live-2")
        talk(call, ["I feel off", "No, that's not it", "None of those", "I really don't know"])
        assert call.phase == Phase.DEFERRED and call.end_reason == "dept_unmatched"

    def test_waits_for_the_preferred_doctor(self, start, data_dir):
        call = start("live-5")
        talk(call, ["I keep getting migraines", "Yes, neurology", "My name is Ana Diaz",
                    "Do you have a female doctor who speaks Spanish? Any day works.",
                    "I'll wait for her. The first time with her, please.", "Yes, book it", "Yes"])
        assert call.phase == Phase.BOOKED
        assert read_appointments(data_dir / "appointments.csv")[-1].doctor_id == "d03"
```

- [ ] **Step 3: Run `./check.sh tests/test_wiring.py`** — Expected: FAIL, `ModuleNotFoundError: No module named 'booking.wiring'`.

- [ ] **Step 4: Implement `booking/wiring.py` and `booking/cli.py`.**

- [ ] **Step 5: Run `./check.sh`** — Expected: all passed; `tests/test_live.py` deselected.

- [ ] **Step 6: Live checks** — only if `OPENROUTER_API_KEY` is already exported (never write or print it): `./check.sh -m live -s`. Expected: 6 passed. These are prompt-behaviour spot checks: on a failure, read the printed transcript, adjust `INSTRUCTIONS` (never the code gates), and re-run; after two rounds, report what still fails instead of looping. If the key is not set, skip and say so in the report.

- [ ] **Step 7: Write `README.md`** in the packet's voice: what it is; assumptions; setup (`python3 -m venv .venv && source .venv/bin/activate`, `pip install -r requirements.txt`, `export OPENROUTER_API_KEY=...`, optional `BOOKING_MODEL`); `./check.sh` and `./check.sh -m live`; `python3 -m booking.cli`; **Agents and their tools** (the table from this plan, plus a 4-line example of swapping one tool with `dataclasses.replace` and one of running the assistant with a different model); what code enforces vs. what the prompt asks for (spec §3.2); the demo scripts (spec §9, items 3-11); where traces go; known limitations (keyword guard plus LLM judgement for emergencies, one booking per call, no cancel/reschedule, prompt rules checked only by live spot checks); "Say out loud" (the LLM picks lookups and words, code decides what gets written; why tools are plain callables; what the trace is for).

- [ ] **Step 8: Reset demo data**: `git checkout data/appointments.csv` (the live checks use a temp copy, but the CLI writes to `data/`).

- [ ] **Step 9: Commit** `feat: wiring, cli, live checks, readme`

---

### Task 12 (stretch): Browser voice

Only if Tasks 1-11 are done inside the 3 hours. Spec §3.8 is the authority for every TTS value.

**Files:**
- Create: `voice/__init__.py`, `voice/tools.py`, `voice/tts.py`, `voice/render_scripts.py`, `voice/server.py`, `voice/static/index.html`, `voice/scripts/*.wav`
- Test: `tests/test_voice.py`

**Interfaces:**
- `voice/tools.py`: `VoiceTools(transcribe: Callable[[bytes], str], speak: Callable[[str], bytes])`.
- `voice/tts.py`: `openrouter_tts(model=None, voice=None, timeout=3.0) -> Callable[[str], bytes]`: `POST https://openrouter.ai/api/v1/audio/speech` with `{"model": TTS_MODEL or "google/gemini-3.8-flash-lite-tts", "input": text, "voice": TTS_VOICE or "Kore", "instructions": "Speak clearly, calmly, and warmly. Use a natural pace.", "response_format": "wav"}` via `httpx`; non-2xx or timeout -> `TTSFailed`.
- `voice/render_scripts.py`: renders every `booking/call.py` `MSG_*` without a `{placeholder}` to `voice/scripts/<msg_name_lowercase>.wav` (run once with the key; commit the WAVs).
- `voice/server.py`: FastAPI app with `POST /turn` (`session_id`, `text`) -> `{text, audio_b64 | null, phase}`; a plain `def` route (FastAPI runs it in a thread, so `run_sync` is safe); sessions in a dict of `build_call(...)`; the server receives a `VoiceTools`, never a vendor client; a reply that equals a pre-recorded script plays the committed WAV with no TTS call; any other reply goes to `speak`; `TTSFailed` -> `audio_b64: null` and a `tts_failed` trace event. Audio upload returns 501 until an STT vendor is chosen (spec §3.8).
- `voice/static/index.html`: text box (and mic button once STT exists), transcript list, `<audio>` playback.

- [ ] **Step 1: Write the failing tests** in `tests/test_voice.py`: `POST /turn` with a `Script` model and `VoiceTools(transcribe=lambda b: "", speak=lambda t: b"RIFF")` returns the agent text, base64 audio and phase; "chest pain" returns the committed 911 WAV and `speak` is never called; a `speak` that raises `TTSFailed` returns `audio_b64: null` with phase unchanged; every placeholder-free `MSG_*` has a WAV in `voice/scripts/`.
- [ ] **Step 2: Run** `./check.sh tests/test_voice.py` — Expected: FAIL, module not found.
- [ ] **Step 3: Implement**; render the scripts once (key exported, never written).
- [ ] **Step 4: Run** `./check.sh` — Expected: all passed. Then `uvicorn voice.server:app` and check spec §9 item 12 by hand.
- [ ] **Step 5: Commit** `feat: browser voice with openrouter tts (stretch)`
