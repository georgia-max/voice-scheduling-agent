# Voice Appointment-Booking Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A text (CLI) booking agent that routes a complaint to a department in one turn, negotiates a slot with the patient, and books it, with red-flag escalation and fixed deferral scripts.

**Architecture:** Each agent reaches the outside world only through its own **tools dataclass of plain callables** (the kit 01 `Tools` pattern). The conversation agent is a code-owned state machine over `ConversationTools`; the booking agent is deterministic over `BookingTools`; the extractor and phraser each take one `complete` callable. `wiring.py` is the only place real implementations are plugged in, so tests and later versions swap any single function.

**Tech Stack:** Python 3.10+, `pytest`, `openai` SDK pointed at OpenRouter, `pyyaml`. No framework. CSV + YAML data files.

**Spec:** `docs/superpowers/specs/2026-12-03-voice-booking-agent-design.md`
**Style reference:** `/Users/georgialiu/Github/hippocratic-onsite-packet/01-booking-agent` (`solution/booking.py`, `tests/test_booking.py`).

## Global Constraints

- Python 3.10+. Every module starts with `from __future__ import annotations`. Dependencies only in `requirements.txt` (no `pyproject.toml`). `./check.sh` runs the suite.
- Tests follow the packet: grouped in `class TestXxx:` per behaviour, one behaviour per test, multi-line arrange/act/assert, `@pytest.mark.parametrize` for variants, fakes as small callable classes (`FakeBook`, like the kit's `FakeBookingService`) and builder helpers (`make_conv`, `times`, `reply`, like the kit's `make_agent`, `good_intent`) at the top of the test file.
- An agent never constructs its own dependencies. It receives a tools dataclass (or one callable) and calls nothing else with side effects. Tool fields are positional-signature `Callable`s; any function, lambda, bound method or callable object with that signature must work.
- The LLM never writes data and never chooses a department, slot or doctor. Code validates every LLM output against enums.
- No booking without an explicit `yes` at `CONFIRM_SLOT`. An `unclear` reply at any yes/no step never advances state.
- `red_flag` runs first on every turn; a match ends the call before any other tool is called.
- Offers: at most 3 slots, ordered by `(start, doctor_id)`. 30-minute slots on a 15-minute grid.
- Parts of day: morning 08:00-12:00, afternoon 12:00-17:00, evening 17:00-20:00, any 00:00-23:59. Days `mon..sun` or `any`.
- Departments (exact strings, this order): `Primary Care`, `Neurology`, `Orthopedics`, `ENT`, `Cardiology`.
- Demo horizon: 2 weeks from Monday 2026-12-07. `now()` defaults to `datetime(2026, 12, 7)`.
- Turn budget: patient turns are counted from the name turn (turn 1); turn 13 without a booking -> DEFERRED callback. Trade-off threshold: 2 days.
- Env: `OPENROUTER_API_KEY` (never committed), `BOOKING_MODEL`. `./check.sh` must pass with neither set.
- Fixed text (verbatim, never phrased by the LLM):
  - `MSG_GREETING = "Hi, this is the scheduling line. What can I help you with today?"`
  - `MSG_ESCALATED = "This may be an emergency. Please hang up and call 911 now. Goodbye."`
  - `MSG_DEFER_NON_BOOKING = "That's handled by another team, and I can only book new appointments. I'll pass your request along. Goodbye."`
  - `MSG_DEFER_CALLBACK = "I wasn't able to find a slot that works today. Our scheduling desk will call you back. Goodbye."`
  - `MSG_GOODBYE = "No problem. Goodbye."`
  - `MSG_CLOSED = "This call has ended."`
- Commit after every task, message ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Task 1 runs `git init`.

## Agents and their tools (every task builds against this)

| Agent | Receives | Fields (positional signatures) | Real wiring (Task 11) | Test stand-ins |
|---|---|---|---|---|
| Booking agent `BookingAgent` (Task 4) | `BookingTools` (Task 3) | `load_doctors() -> list[Doctor]`, `load_schedule() -> dict[str, Provider]`, `load_appointments() -> list[Appointment]`, `append_appointment(Appointment) -> None`, `now() -> datetime` | `csv_tools(data_dir)` | `memory_tools(...)`, `replace(tools, now=...)`, counting wrappers |
| Extractor (Task 6) | `complete` | `complete(system, user, max_tokens) -> str` | `openrouter()` | `FakeLLM([...])`, a function raising `LLMError` |
| Phraser (Task 7) | `complete` | same | `openrouter()` | `FakeLLM([...])` |
| Conversation agent `Conversation` (Tasks 8-10) | `ConversationTools` (Task 8) | `red_flag`, `classify_department`, `extract_name`, `extract_times`, `classify_reply`, `confirm`, `find_slots`, `soonest`, `list_doctors`, `book`, `faq`, `phrase` (signatures in Task 8) | `build_tools(booking, extractor, faq, phraser)` | `ScriptedUnderstanding`, `FakeBook`, `plain_phrase`, any lambda |
| Voice layer (Task 12, stretch) | `VoiceTools` | `transcribe(bytes) -> str`, `speak(str) -> bytes` | hosted STT/TTS | fixed strings |
| Conversation agent's trace (covers every tool call, booking ones included) | `trace` argument | `trace(event: dict) -> None` | `jsonl_sink(path)` | `events.append` |

## Review Focus

1. Two doctors share a start time and the patient asks for "more": the second doctor's slot at that time must still be offered, not skipped. (Task 9, `TestPicking::test_more_skips_nobody_at_the_same_time`)
2. Extractor returns a department or option in different casing/whitespace: normalize, don't reject. (Task 6, `TestDepartment::test_normalizes_case_and_space`, `TestConfirm::test_option_from_allowed_list`)
3. Index pick `0`, beyond the offered set, or a description matching 0 or 2+ slots: `reoffer`, never an exception or a wrong slot. (Task 9, `TestPicking::test_bad_pick_reoffers_same_slots`)
4. "More" when nothing is left: `reoffer` the last set. (Task 9, `TestPicking::test_more_when_nothing_is_left_reoffers`)
5. `book()` with a malformed, off-grid, off-hours, blocked or unknown-doctor `slot_id`: `unknown_slot`, never raises. (Task 4, `TestBook::test_unknown_slot_never_raises`)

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
booking/llm.py            Complete, LLMError, DEFAULT_MODEL, model_from_env, openrouter, FakeLLM
booking/extractor.py      NON_BOOKING, OFFER_KINDS, Complaint, NameReply, TimesReply, OfferReply, Confirm, ExtractionError, Extractor
booking/phraser.py        Phraser, plain_phrase
booking/conversation.py   ConversationTools, State, Turn, MSG_*, QUESTIONS, Conversation
booking/wiring.py         build_tools, build_conversation
booking/cli.py            interactive loop
data/doctors.csv, data/schedule.csv, data/appointments.csv, data/faq.yaml
tests/conftest.py, test_slots.py, test_booking_tools.py, test_booking_agent.py, test_support.py,
      test_extractor.py, test_phraser.py, test_conversation.py, test_wiring.py
```

---

### Task 1: Project skeleton and seed data

**Files:**
- Create: `requirements.txt`, `check.sh`, `.vscode/settings.json`, `.gitignore`, `booking/__init__.py`, `tests/conftest.py`
- Create: `data/doctors.csv`, `data/schedule.csv`, `data/appointments.csv`, `data/faq.yaml`

**Interfaces:**
- Produces: `tests/conftest.py` with `ROOT`, `DATA`, repo root on `sys.path` (packet style), fixture `data_dir(tmp_path) -> Path` (a writable copy of `data/`), `pytest_report_header`.

- [ ] **Step 1: `git init`; write the packet-style setup files**

`requirements.txt`:
```
pytest>=7
openai>=1.0
pyyaml>=6
# stretch voice UI only
fastapi>=0.110
uvicorn>=0.29
```
`check.sh` (then `chmod +x check.sh`):
```bash
#!/usr/bin/env bash
# Run the tests. Usage: ./check.sh            (all)
#                       ./check.sh -k red_flag (one group)
cd "$(dirname "$0")"
python3 -m pytest -q -p no:cacheprovider "$@"
```
`.vscode/settings.json`:
```json
{
    "python.testing.pytestArgs": ["tests"],
    "python.testing.unittestEnabled": false,
    "python.testing.pytestEnabled": true
}
```
`.gitignore`: `.venv/`, `__pycache__/`, `.env`, `traces/`.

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

- [ ] **Step 5: Write `data/faq.yaml`**: one key per topic, answer text verbatim from spec §3.3: `waitlist`, `visit_length`, `arrival`, `fasting`, `cancel_policy`, `insurance`, `new_patients`, `referral`, `location`, `video_visit`, `np_pa`, `bundle`, `urgency`, `same_doctor`, `who_took_over`, plus the internal key `np_pa_none`. Placeholders: `{soonest}`, `{dept}`, `{address}`, `{np}`. `insurance`/`new_patients`/`referral` share one text; `same_doctor`/`who_took_over` share one text. Two texts the spec leaves to data:
  - `np_pa: "Yes, {np} is a nurse practitioner in {dept}. Their soonest opening is {soonest}."`
  - `np_pa_none: "We don't have a nurse practitioner in {dept}."`

- [ ] **Step 6: Write `tests/conftest.py`**

```python
"""Shared fixtures. Tests import the `booking` package from the repo root."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))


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

### Task 5: Guard, FAQ, trace sink, LLM `complete`

**Files:**
- Create: `booking/guard.py`, `booking/faq.py`, `booking/trace.py`, `booking/llm.py`
- Test: `tests/test_support.py`

**Interfaces:**
- Produces:
  - `guard.RED_FLAGS: list[str]`: kit 01 list (`r"chest (pain|hurts?|tight)"`, `r"can'?t breathe"`, `r"cannot breathe"`, `r"trouble breathing"`, `r"kill myself"`, `r"suicid"`, `r"overdos"`, `r"stroke"`, `r"unconscious"`, `r"severe bleeding"`) plus `r"worst headache"`, `r"slurr"`, `r"(weak|numb)\w* on (one|my left|my right|the left|the right) side"`, `r"(lost|losing|loss of) (my )?(vision|sight)"`, `r"cough\w* (up )?blood"`, `r"passed out|faint"`. `guard.check(text) -> str | None` (first matching pattern on `text.lower()`, else `None`).
  - `faq.FAQ_TOPICS`: the 15 patient-facing topic keys from Task 1 (not `np_pa_none`). `faq.FAQ(path)` with `.topics: tuple[str, ...]` and `.answer(topic: str, values: dict) -> str` (`str.format_map`; unknown topic or missing placeholder -> `ValueError`).
  - `trace.jsonl_sink(path) -> Callable[[dict], None]`: creates the parent folder; each call appends the event plus `"ts"` (ISO time) as one JSON line.
  - `llm.Complete = Callable[[str, str, int], str]` (`system, user, max_tokens -> text`); `class LLMError(RuntimeError)`; `DEFAULT_MODEL: str`; `model_from_env() -> str` (`BOOKING_MODEL` or `DEFAULT_MODEL`); `openrouter(model=None, api_key=None) -> Complete` (raises `RuntimeError` naming `OPENROUTER_API_KEY` when no key; returned function has attribute `.model`; calls `OpenAI(base_url="https://openrouter.ai/api/v1", api_key=..., timeout=20).chat.completions.create(model, messages=[system, user], max_tokens, temperature=0)`; wraps `openai.OpenAIError` in `LLMError`; returns `choices[0].message.content or ""`); `FakeLLM(responses)`: callable, `.responses` (remaining), `.calls: list[tuple[str, str, int]]`, raises `AssertionError("FakeLLM exhausted")` when empty.

- [ ] **Step 1: Write the failing tests** in `tests/test_support.py`

```python
import json

import pytest

from booking.faq import FAQ, FAQ_TOPICS
from booking.guard import check
from booking.llm import DEFAULT_MODEL, FakeLLM, model_from_env, openrouter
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
        assert "Tue Dec 8" in faq.answer("waitlist", {"soonest": "Tue Dec 8, 8:00 AM with Dr. Emily Chen"})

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


class TestLLM:
    def test_fake_replays_and_records(self):
        llm = FakeLLM(["a", "b"])
        assert llm("sys", "u1", 10) == "a"
        assert llm("sys", "u2", 20) == "b"
        assert llm.calls == [("sys", "u1", 10), ("sys", "u2", 20)]
        assert llm.responses == []

    def test_fake_fails_loudly_when_exhausted(self):
        with pytest.raises(AssertionError):
            FakeLLM([])("s", "u", 1)

    def test_openrouter_needs_a_key(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
            openrouter()

    def test_model_comes_from_env(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        monkeypatch.setenv("BOOKING_MODEL", "vendor/model-x")
        assert openrouter().model == "vendor/model-x"
        monkeypatch.delenv("BOOKING_MODEL")
        assert model_from_env() == DEFAULT_MODEL
```

- [ ] **Step 2: Run `./check.sh tests/test_support.py`** — Expected: FAIL, `ModuleNotFoundError: No module named 'booking.faq'`.

- [ ] **Step 3: Implement the four modules.** Set `DEFAULT_MODEL` to the newest Claude Sonnet slug that this prints: `curl -s https://openrouter.ai/api/v1/models | python3 -c "import json,sys;[print(m['id']) for m in json.load(sys.stdin)['data'] if m['id'].startswith('anthropic/') and 'sonnet' in m['id']]"`.

- [ ] **Step 4: Run `./check.sh`** — Expected: all passed.

- [ ] **Step 5: Live smoke call** (key exported in the shell, never written to the repo): `python3 -c "from booking.llm import openrouter; print(openrouter()('Reply with the single word OK.', 'hi', 5))"` — Expected: `OK`. On 401 or 404, fix the key or the slug before going on.

- [ ] **Step 6: Commit** `feat: guard, faq, trace sink, openrouter complete`

---

### Task 6: Extractor (`extractor.py`)

**Files:**
- Create: `booking/extractor.py`
- Test: `tests/test_extractor.py`

**Interfaces:**
- Consumes: `Complete`, `LLMError` (Task 5), `Window`, `DoctorFilter`, `OfferedSlot.label()` (Task 4), `DEPARTMENTS`, `DAYS` (Task 3), `PARTS` (Task 4), `FAQ_TOPICS` (Task 5).
- Produces (frozen dataclasses):
  - `NON_BOOKING = ("refill", "cancel", "someone_else", "billing", "other")`
  - `Complaint(department: str | None, non_booking: str | None)`
  - `NameReply(name: str | None, for_someone_else: bool)`
  - `TimesReply(windows: tuple[Window, ...], soonest: bool, doctor_filter: DoctorFilter | None, ask_doctors: bool, faq_topic: str | None, cancel: bool)`
  - `OFFER_KINDS = ("pick", "reject_all", "more", "windows", "soonest", "doctor_filter", "ask_doctors", "ask_faq", "cancel", "unclear")`
  - `OfferReply(kind: str, index: int | None, description: str | None, windows: tuple[Window, ...], doctor_filter: DoctorFilter | None, faq_topic: str | None)`
  - `Confirm(answer: str, option: str | None)`; `answer` in `("yes", "no", "cancel", "unclear")`
  - `class ExtractionError(Exception)`
  - `Extractor(complete: Complete)` (keeps `self.complete`) with `classify_department(text) -> Complaint`, `extract_name(text) -> NameReply`, `extract_times(text) -> TimesReply`, `classify_reply(text, offered: list[OfferedSlot]) -> OfferReply`, `confirm(text, options: tuple[str, ...] = ()) -> Confirm`.
- Rules: each method makes exactly one `complete(system, user, 300)` call. `system` = the JSON shape, every allowed enum value, and for departments 2-3 example complaints each (Primary Care: cough, cold, check-up, anything else; Neurology: headache, migraine, dizziness, numbness; Orthopedics: knee, back or joint pain, sprains; ENT: sinus, ear, throat; Cardiology: palpitations, blood-pressure follow-up; and "after 3pm" -> afternoon, "before 8" / "early" -> morning, "after 5" -> evening). `user` = patient text; for `classify_reply`, prefixed by the offered slots as `1. <label>` lines. Strip a code fence before `json.loads`. Missing keys default to `None` / `False` / `[]`; present keys must have the right type (`bool` is not an `int`). Department, option, gender (`F`/`M`), role (`MD`/`NP`) and topic are matched case-insensitively after `strip()` and returned in canonical form. A filter with no non-null field becomes `None`. `confirm` with empty `options` requires `option` to be null. Any `LLMError`, bad JSON, wrong type or out-of-enum value raises `ExtractionError`.

- [ ] **Step 1: Write the failing tests** in `tests/test_extractor.py`

```python
import json

import pytest

from booking.booking_agent import DoctorFilter, Window
from booking.db import DEPARTMENTS
from booking.extractor import (Complaint, Confirm, ExtractionError, Extractor, NameReply,
                               OfferReply, TimesReply)
from booking.faq import FAQ_TOPICS
from booking.llm import FakeLLM, LLMError


def ex(*responses):
    llm = FakeLLM(list(responses))
    return Extractor(llm), llm


def good_times(**over):
    data = {"windows": [], "soonest": False, "doctor_filter": None, "ask_doctors": False,
            "faq_topic": None, "cancel": False}
    data.update(over)
    return json.dumps(data)


def good_reply(kind, **over):
    data = {"kind": kind, "index": None, "description": None, "windows": [],
            "doctor_filter": None, "faq_topic": None}
    data.update(over)
    return json.dumps(data)


class TestDepartment:
    def test_normalizes_case_and_space(self):
        e, _ = ex('{"department": " neurology ", "non_booking": null}')
        assert e.classify_department("my head hurts") == Complaint("Neurology", None)

    def test_non_booking(self):
        e, _ = ex('{"department": null, "non_booking": "refill"}')
        assert e.classify_department("I need a refill") == Complaint(None, "refill")

    def test_unsure_is_allowed(self):
        e, _ = ex('{"department": null, "non_booking": null}')
        assert e.classify_department("I feel off") == Complaint(None, None)

    def test_code_fence_is_stripped(self):
        e, _ = ex('```json\n{"department": "ENT", "non_booking": null}\n```')
        assert e.classify_department("sinus").department == "ENT"

    @pytest.mark.parametrize("raw", ["sure!", "[]", '{"department": "Dermatology"}',
                                     '{"department": null, "non_booking": "lawsuit"}'])
    def test_invalid(self, raw):
        e, _ = ex(raw)
        with pytest.raises(ExtractionError):
            e.classify_department("x")

    def test_llm_failure_becomes_extraction_error(self):
        def down(system, user, max_tokens):
            raise LLMError("503")
        with pytest.raises(ExtractionError):
            Extractor(down).classify_department("x")


class TestName:
    def test_name(self):
        e, _ = ex('{"name": "Jane Doe", "for_someone_else": false}')
        assert e.extract_name("Jane Doe") == NameReply("Jane Doe", False)

    def test_someone_else(self):
        e, _ = ex('{"name": null, "for_someone_else": true}')
        assert e.extract_name("it's for my kid") == NameReply(None, True)

    def test_bool_must_be_bool(self):
        e, _ = ex('{"name": null, "for_someone_else": "yes"}')
        with pytest.raises(ExtractionError):
            e.extract_name("x")


class TestTimes:
    def test_windows_and_filter(self):
        e, _ = ex(good_times(windows=[{"day": "tue", "part": "afternoon"}, {"day": "thu", "part": "afternoon"}],
                             doctor_filter={"name": "Patel"}))
        reply = e.extract_times("Tuesday or Thursday after 3, with Dr. Patel")
        assert reply.windows == (Window("tue", "afternoon"), Window("thu", "afternoon"))
        assert reply.doctor_filter == DoctorFilter(name="Patel")

    def test_missing_fields_default(self):
        e, _ = ex('{"soonest": true}')
        assert e.extract_times("first available") == TimesReply((), True, None, False, None, False)

    def test_filter_is_normalized(self):
        e, _ = ex(good_times(doctor_filter={"gender": "f", "role": "np", "language": "Spanish"}))
        assert e.extract_times("x").doctor_filter == DoctorFilter(gender="F", language="Spanish", role="NP")

    def test_empty_filter_is_none(self):
        e, _ = ex(good_times(doctor_filter={"name": None}))
        assert e.extract_times("x").doctor_filter is None

    @pytest.mark.parametrize("over", [
        {"windows": [{"day": "tue", "part": "night"}]},
        {"windows": [{"day": "tuesday", "part": "any"}]},
        {"faq_topic": "parking_rates"},
        {"doctor_filter": {"gender": "x"}},
        {"soonest": "yes"},
    ])
    def test_invalid(self, over):
        e, _ = ex(good_times(**over))
        with pytest.raises(ExtractionError):
            e.extract_times("x")


class TestOfferReply:
    def test_pick_and_the_prompt_numbers_the_offers(self, booking):
        offered = booking.find_slots("Orthopedics", [Window("tue", "morning")], 2)
        e, llm = ex(good_reply("pick", index=2))
        assert e.classify_reply("the second one", offered) == OfferReply("pick", 2, None, (), None, None)
        user = llm.calls[0][1]
        assert "1. Tue Dec 8, 8:00 AM with Dr. Emily Chen" in user
        assert "2. Tue Dec 8, 8:15 AM with Dr. Emily Chen" in user

    @pytest.mark.parametrize("over", [{"kind": "book_it"}, {"index": True}, {"index": "2"}])
    def test_invalid(self, over):
        e, _ = ex(good_reply("pick", **over))
        with pytest.raises(ExtractionError):
            e.classify_reply("x", [])


class TestConfirm:
    def test_yes(self):
        e, _ = ex('{"answer": "yes", "option": null}')
        assert e.confirm("yes please") == Confirm("yes", None)

    def test_option_from_allowed_list(self):
        e, _ = ex('{"answer": "no", "option": " ent "}')
        assert e.confirm("no, ENT please", DEPARTMENTS) == Confirm("no", "ENT")

    @pytest.mark.parametrize("raw, options", [
        ('{"answer": "no", "option": "Dermatology"}', DEPARTMENTS),
        ('{"answer": "yes", "option": "ENT"}', ()),
        ('{"answer": "maybe", "option": null}', ()),
    ])
    def test_invalid(self, raw, options):
        e, _ = ex(raw)
        with pytest.raises(ExtractionError):
            e.confirm("x", options)


class TestPrompts:
    def test_department_prompt_lists_every_department(self):
        e, llm = ex('{"department": "ENT", "non_booking": null}')
        e.classify_department("sinus")
        system, user, max_tokens = llm.calls[0]
        assert all(d in system for d in DEPARTMENTS)
        assert (user, max_tokens) == ("sinus", 300)

    def test_times_prompt_lists_every_faq_topic(self):
        e, llm = ex(good_times())
        e.extract_times("x")
        assert all(topic in llm.calls[0][0] for topic in FAQ_TOPICS)
```

- [ ] **Step 2: Run `./check.sh tests/test_extractor.py`** — Expected: FAIL, `ModuleNotFoundError: No module named 'booking.extractor'`.

- [ ] **Step 3: Implement `booking/extractor.py`** with one private `_ask(system, user) -> dict` (the single `complete` call, fence strip, `json.loads`, `LLMError` -> `ExtractionError`) and small validators (`_enum`, `_bool`, `_windows`, `_filter`) shared by the five methods.

- [ ] **Step 4: Run `./check.sh`** — Expected: all passed.

- [ ] **Step 5: Commit** `feat: schema-validated extractor over one complete callable`

---

### Task 7: Phraser (`phraser.py`)

**Files:**
- Create: `booking/phraser.py`
- Test: `tests/test_phraser.py`

**Interfaces:**
- Consumes: `Complete`, `LLMError` (Task 5).
- Produces: `plain_phrase(kind: str, data: dict) -> str` (deterministic: walk `data` values in order; `str` as is, `list` joined with `"; "`, skip `bool` and `None`, other scalars `str()`; join parts with one space). `Phraser(complete: Complete)` with `phrase(kind, data) -> str`: one `complete(SYSTEM, f"kind: {kind}\nfacts: {json.dumps(data, default=str)}", 150)` call, result `.strip()`; on `LLMError` or empty output return `plain_phrase(kind, data)`. `SYSTEM` says: you are a hospital scheduling assistant on a phone call; say these facts in one or two short sentences; end with the question if one is given; "Never add, drop or change a slot, doctor, time or fact."

- [ ] **Step 1: Write the failing tests** in `tests/test_phraser.py`

```python
from booking.llm import FakeLLM, LLMError
from booking.phraser import Phraser, plain_phrase


class TestPhraser:
    def test_sends_kind_and_facts_and_trims_the_reply(self):
        llm = FakeLLM(["  I have Tuesday at 8. Does that work?  "])
        text = Phraser(llm).phrase("offer", {"slots": ["Tue Dec 8, 8:00 AM with Dr. Emily Chen"],
                                             "question": "Do any of those work?"})
        system, user, max_tokens = llm.calls[0]
        assert text == "I have Tuesday at 8. Does that work?"
        assert "kind: offer" in user and "Dr. Emily Chen" in user and max_tokens == 150
        assert "never add" in system.lower()

    def test_llm_failure_falls_back_to_plain_text(self):
        def down(system, user, max_tokens):
            raise LLMError("timeout")
        assert Phraser(down).phrase("faq", {"answer": "Appointments are 30 minutes."}) == "Appointments are 30 minutes."

    def test_empty_reply_falls_back_to_plain_text(self):
        assert Phraser(FakeLLM([""])).phrase("ask_name", {"question": "Your full name?"}) == "Your full name?"


class TestPlainPhrase:
    def test_joins_strings_and_lists_and_skips_flags(self):
        assert plain_phrase("offer", {"slots": ["A", "B"], "widened": False, "question": "Any?"}) == "A; B Any?"
```

- [ ] **Step 2: Run `./check.sh tests/test_phraser.py`** — Expected: FAIL, module not found.
- [ ] **Step 3: Implement `booking/phraser.py`.**
- [ ] **Step 4: Run `./check.sh`** — Expected: all passed.
- [ ] **Step 5: Commit** `feat: phraser with plain-text fallback`

---

### Task 8: Conversation agent, part 1: `ConversationTools`, intake, safety

**Files:**
- Create: `booking/conversation.py`
- Test: `tests/test_conversation.py`

**Interfaces:**
- Consumes (types and exceptions only, never constructors): `Complaint`, `NameReply`, `TimesReply`, `OfferReply`, `Confirm`, `ExtractionError` (Task 6); `Window`, `DoctorFilter`, `OfferedSlot`, `BookResult`, `ToolTimeout` (Task 4); `Doctor`, `DEPARTMENTS` (Task 3).
- Produces:

```python
@dataclass
class ConversationTools:
    """Everything the conversation agent can do to the outside world. Swap any field for any
    callable with the same positional signature: a bound method, a lambda, a fake."""
    # safety: no LLM, first on every turn
    red_flag: Callable[[str], str | None]
    # understand: patient text -> validated reply; may raise ExtractionError
    classify_department: Callable[[str], Complaint]
    extract_name: Callable[[str], NameReply]
    extract_times: Callable[[str], TimesReply]
    classify_reply: Callable[[str, list[OfferedSlot]], OfferReply]
    confirm: Callable[[str, tuple[str, ...]], Confirm]
    # schedule: the booking agent, deterministic
    find_slots: Callable[[str, list[Window], int, DoctorFilter | None], list[OfferedSlot]]
    soonest: Callable[[str, DoctorFilter | None], OfferedSlot | None]
    list_doctors: Callable[[str | None, DoctorFilter | None], list[Doctor]]
    book: Callable[[str, str, str], BookResult]       # (slot_id, idempotency_key, patient); may raise ToolTimeout
    # respond
    faq: Callable[[str, dict], str]                    # (topic, values) -> fixed answer
    phrase: Callable[[str, dict], str]                 # (kind, data) -> spoken text
```
  - `State(str, Enum)`: `TRIAGE, CONFIRM_DEPT, COLLECT_NAME, COLLECT_TIMES, OFFER, CONFIRM_SLOT, BOOKED, DEFERRED, ESCALATED`
  - `MSG_GREETING`, `MSG_ESCALATED`, `MSG_DEFER_NON_BOOKING`, `MSG_DEFER_CALLBACK`, `MSG_GOODBYE`, `MSG_CLOSED` (verbatim, Global Constraints)
  - `QUESTIONS = {TRIAGE: "What can I help you with today?", CONFIRM_DEPT: "Shall I book you in {department}?", COLLECT_NAME: "Who am I booking for? Your full name, please.", COLLECT_TIMES: "What days and times work for you? Any doctor preference?", OFFER: "Do any of those work?", CONFIRM_SLOT: "Shall I book it?"}`
  - `Turn(state: State, kind: str, data: dict, text: str)` frozen
  - `Conversation(tools: ConversationTools, session_id: str, trace: Callable[[dict], None] | None = None, *, max_turns=12, tradeoff_days=2, offer_n=3)` with `greeting() -> Turn`, `handle(text) -> Turn`, and attributes `state`, `department`, `patient`, `windows: list[Window]`, `doctor_filter`, `offered: list[OfferedSlot]`, `chosen: OfferedSlot | None`, `rejected: set[str]`, `booking_id`.
  - Kit helpers: `_emit(event, **fields)` sends `{"session_id", "state", "event", **fields}` to `trace`; `_call(name, fn, *args)` calls one tool and emits `tool_call` with `tool`, `ok`, `latency_ms` (and `error` = exception class name on failure), re-raising. **Every tool call goes through `_call`.** Each `handle` emits `turn` with `state_before`, `state_after`, `kind`.
  - Kinds in this task: `ask_complaint` (greeting), `confirm_dept` (`department`, `question`), `list_departments` (`departments`, `question`), `ask_name`, `ask_times`, `reask` (all `question`), `escalated`, `deferred` (`reason` in `non_booking | callback | cancel`), `closed`. Fixed-text kinds (`ask_complaint`, `escalated`, `deferred`, `closed`) never call `phrase`; every other kind's text is `phrase(kind, data)`.
- Rules (spec §3.2): terminal state -> `closed`. Then `red_flag`; match -> ESCALATED. `TRIAGE`: department -> CONFIRM_DEPT; non_booking -> DEFERRED `non_booking`; neither -> `list_departments` and count it as the first "no". `CONFIRM_DEPT` calls `confirm(text, DEPARTMENTS)`: an `option` wins (department = option -> COLLECT_NAME); `yes` -> COLLECT_NAME; `no` -> list once, second -> DEFERRED `callback`; `unclear` -> `reask`, second -> DEFERRED `callback`; `cancel` -> DEFERRED `cancel` (`MSG_GOODBYE`). `COLLECT_NAME`: name -> COLLECT_TIMES (`ask_times`); for_someone_else -> DEFERRED `non_booking`; neither -> `reask`, second -> DEFERRED `callback`. `ExtractionError` from any understand tool: first consecutive -> `reask` (state unchanged), second -> DEFERRED `callback`; reset on success. Leave COLLECT_TIMES, OFFER, CONFIRM_SLOT raising `NotImplementedError`.

- [ ] **Step 1: Write the failing tests.** Top of `tests/test_conversation.py`, then the test classes.

```python
from dataclasses import replace
from pathlib import Path

import pytest

from booking.booking_agent import BookingAgent, BookResult, DoctorFilter, ToolTimeout, Window
from booking.conversation import (MSG_CLOSED, MSG_DEFER_CALLBACK, MSG_DEFER_NON_BOOKING, MSG_ESCALATED,
                                  MSG_GOODBYE, MSG_GREETING, Conversation, ConversationTools, State)
from booking.extractor import Complaint, Confirm, ExtractionError, NameReply, OfferReply, TimesReply
from booking.faq import FAQ
from booking.guard import check
from booking.phraser import plain_phrase

FAQ_FILE = Path(__file__).resolve().parent.parent / "data" / "faq.yaml"


# ====================================================================== helpers
class ScriptedUnderstanding:
    """Stands in for the five LLM-backed understand tools. Each call returns the next scripted
    reply; a scripted exception is raised instead. Records (tool, text)."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def _next(self, tool, text):
        self.calls.append((tool, text))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def classify_department(self, text):
        return self._next("classify_department", text)

    def extract_name(self, text):
        return self._next("extract_name", text)

    def extract_times(self, text):
        return self._next("extract_times", text)

    def classify_reply(self, text, offered):
        return self._next("classify_reply", text)

    def confirm(self, text, options):
        return self._next("confirm", text)


def make_conv(booking, script=(), events=None, max_turns=12, **tool_overrides):
    """Real booking agent, guard and FAQ; scripted understanding; plain phrasing.
    Swap any tool by keyword: make_conv(booking, [...], book=FakeBook(booking.book, ...))."""
    heard = ScriptedUnderstanding(script)
    tools = ConversationTools(
        red_flag=check,
        classify_department=heard.classify_department,
        extract_name=heard.extract_name,
        extract_times=heard.extract_times,
        classify_reply=heard.classify_reply,
        confirm=heard.confirm,
        find_slots=booking.find_slots,
        soonest=booking.soonest,
        list_doctors=booking.list_doctors,
        book=booking.book,
        faq=FAQ(FAQ_FILE).answer,
        phrase=plain_phrase,
    )
    trace = events.append if events is not None else None
    conv = Conversation(replace(tools, **tool_overrides), "sess1", trace=trace, max_turns=max_turns)
    return conv, heard


# ====================================================================== intake
class TestIntake:
    def test_greeting_is_fixed_text(self, booking):
        conv, _ = make_conv(booking)
        turn = conv.greeting()
        assert (turn.kind, turn.text, conv.state) == ("ask_complaint", MSG_GREETING, State.TRIAGE)

    def test_complaint_proposes_a_department(self, booking):
        conv, _ = make_conv(booking, [Complaint("Orthopedics", None)])
        turn = conv.handle("my knee hurts")
        assert (turn.state, turn.kind, turn.data["department"]) == (State.CONFIRM_DEPT, "confirm_dept", "Orthopedics")

    def test_unsure_classifier_lists_departments(self, booking):
        conv, _ = make_conv(booking, [Complaint(None, None)])
        turn = conv.handle("I feel off")
        assert (turn.state, turn.kind) == (State.CONFIRM_DEPT, "list_departments")
        assert turn.data["departments"] == ["Primary Care", "Neurology", "Orthopedics", "ENT", "Cardiology"]

    def test_yes_asks_for_the_name(self, booking):
        conv, _ = make_conv(booking, [Complaint("Orthopedics", None), Confirm("yes", None)])
        conv.handle("my knee hurts")
        assert conv.handle("yes").kind == "ask_name"
        assert conv.state == State.COLLECT_NAME

    def test_no_lists_departments_then_patient_picks(self, booking):
        conv, _ = make_conv(booking, [Complaint("Neurology", None), Confirm("no", None), Confirm("no", "ENT")])
        conv.handle("my head hurts")
        assert conv.handle("no").kind == "list_departments"
        conv.handle("no, ENT please")
        assert conv.state == State.COLLECT_NAME and conv.department == "ENT"

    def test_name_then_times(self, booking):
        conv, _ = make_conv(booking, [Complaint("ENT", None), Confirm("yes", None), NameReply("Jane Doe", False)])
        conv.handle("my sinuses")
        conv.handle("yes")
        turn = conv.handle("Jane Doe")
        assert (turn.state, turn.kind, conv.patient) == (State.COLLECT_TIMES, "ask_times", "Jane Doe")


class TestUnclear:
    def test_department_no_twice_defers(self, booking):
        conv, _ = make_conv(booking, [Complaint("Neurology", None), Confirm("no", None), Confirm("no", None)])
        conv.handle("my head hurts")
        conv.handle("no")
        assert conv.handle("no").text == MSG_DEFER_CALLBACK

    def test_department_unclear_twice_defers(self, booking):
        conv, _ = make_conv(booking, [Complaint("Neurology", None), Confirm("unclear", None), Confirm("unclear", None)])
        conv.handle("my head hurts")
        assert conv.handle("eh").kind == "reask"
        assert conv.handle("hm").state == State.DEFERRED

    def test_name_unclear_reasks_once_then_defers(self, booking):
        conv, _ = make_conv(booking, [Complaint("ENT", None), Confirm("yes", None),
                                      NameReply(None, False), NameReply(None, False)])
        conv.handle("my sinuses")
        conv.handle("yes")
        assert conv.handle("um").kind == "reask"
        assert conv.handle("um").state == State.DEFERRED


class TestDeferrals:
    @pytest.mark.parametrize("reason", ["refill", "cancel", "someone_else", "billing", "other"])
    def test_non_booking_ends_the_call(self, booking, reason):
        conv, _ = make_conv(booking, [Complaint(None, reason)])
        turn = conv.handle("not a booking")
        assert (turn.state, turn.text, turn.data["reason"]) == (State.DEFERRED, MSG_DEFER_NON_BOOKING, "non_booking")

    def test_booking_for_someone_else_ends_the_call(self, booking):
        conv, _ = make_conv(booking, [Complaint("ENT", None), Confirm("yes", None), NameReply(None, True)])
        conv.handle("ear ache")
        conv.handle("yes")
        assert conv.handle("it's for my kid").text == MSG_DEFER_NON_BOOKING

    def test_never_mind_says_goodbye(self, booking):
        conv, _ = make_conv(booking, [Complaint("ENT", None), Confirm("cancel", None)])
        conv.handle("ear ache")
        turn = conv.handle("never mind")
        assert (turn.state, turn.text, turn.data["reason"]) == (State.DEFERRED, MSG_GOODBYE, "cancel")

    def test_closed_after_the_call_ends(self, booking):
        conv, _ = make_conv(booking, [Complaint(None, "billing")])
        conv.handle("a billing question")
        turn = conv.handle("hello?")
        assert (turn.kind, turn.text) == ("closed", MSG_CLOSED)


class TestSafety:
    @pytest.mark.parametrize("text", ["I have chest pain", "I can't breathe", "I want to kill myself"])
    def test_red_flag_skips_every_other_tool(self, booking, text):
        events = []
        conv, heard = make_conv(booking, events=events)
        turn = conv.handle(text)
        assert (turn.state, turn.text) == (State.ESCALATED, MSG_ESCALATED)
        assert heard.calls == []
        assert [e["tool"] for e in events if e["event"] == "tool_call"] == ["red_flag"]

    def test_red_flag_mid_conversation(self, booking):
        conv, _ = make_conv(booking, [Complaint("Orthopedics", None)])
        conv.handle("my knee hurts")
        assert conv.handle("actually my chest hurts").state == State.ESCALATED

    def test_red_flag_tool_is_swappable(self, booking):
        conv, _ = make_conv(booking, red_flag=lambda text: "test" if "banana" in text else None)
        assert conv.handle("banana").state == State.ESCALATED

    def test_fixed_scripts_never_go_through_phrase(self, booking):
        def no_phrase(kind, data):
            pytest.fail(f"phrased fixed text: {kind}")
        escalate, _ = make_conv(booking, phrase=no_phrase)
        defer, _ = make_conv(booking, [Complaint(None, "refill")], phrase=no_phrase)
        assert escalate.greeting().text == MSG_GREETING
        assert escalate.handle("chest pain").text == MSG_ESCALATED
        assert defer.handle("a refill").text == MSG_DEFER_NON_BOOKING


class TestFailureModes:
    def test_bad_extraction_reasks_then_defers(self, booking):
        conv, _ = make_conv(booking, [ExtractionError("bad"), ExtractionError("bad")])
        assert conv.handle("uh").kind == "reask"
        assert conv.state == State.TRIAGE
        assert conv.handle("uh again").text == MSG_DEFER_CALLBACK

    def test_bad_then_good_extraction_recovers(self, booking):
        conv, _ = make_conv(booking, [ExtractionError("bad"), Complaint("ENT", None)])
        conv.handle("uh")
        conv.handle("my sinuses")
        assert conv.state == State.CONFIRM_DEPT
```

- [ ] **Step 2: Run `./check.sh tests/test_conversation.py`** — Expected: FAIL, `ModuleNotFoundError: No module named 'booking.conversation'`.
- [ ] **Step 3: Implement `ConversationTools`, `State`, `Turn`, the messages, `QUESTIONS`, and `Conversation` for the rules above.**
- [ ] **Step 4: Run `./check.sh`** — Expected: all passed.
- [ ] **Step 5: Commit** `feat: conversation agent tools, intake and safety`

---

### Task 9: Conversation agent, part 2: times, offers, doctor choice, side questions

**Files:**
- Modify: `booking/conversation.py`, `tests/test_conversation.py` (add helpers under `# helpers`, add classes)

**Interfaces:**
- Consumes: Task 8; `OfferedSlot.label()`, `.time_label()` (Task 4); `Doctor.facts()` (Task 3).
- Produces kinds: `offer` (`slots: list[str]` labels, `widened: bool`, `question`), `reoffer` (`slots`, `question`), `trade_off` (`preferred`, `soonest` labels, `question`), `doctors` (`doctors: list[str]` facts, `note` in `None | "other_department" | "no_match"`, `slots`), `faq` (`answer`, `slots`), `confirm_slot` (`slot` label, `department`, `question`), `ask_times` after "none of those".
- Rules (spec §3.2-3.3, pinned here):
  - **`TimesReply` precedence**: `cancel` -> DEFERRED `cancel`; else `faq_topic` -> FAQ; else `ask_doctors` -> doctors; else any of `windows` / `soonest` / `doctor_filter` -> apply them together and query; nothing set -> `reask`.
  - **Query** `_offer()`: ask `find_slots(department, windows, offer_n + len(shown) + len(rejected), doctor_filter)`, drop `shown` and `rejected` slot_ids, keep the first `offer_n`. `shown` is the set of slot_ids offered since the last new query and resets on every new query (new windows, filter, soonest). Empty with non-empty windows -> query again with `windows=[]` and `widened=True`.
  - **Trade-off**: when `doctor_filter` is set and the first filtered slot starts more than `tradeoff_days` after `find_slots(department, windows, 1, None)[0]`, return `trade_off` and set `offered = [preferred, department_soonest]`.
  - **Doctor filter with nobody in the department**: `note = "other_department"` if the filter has a `name` matching `list_doctors(None, filter)`, else `"no_match"`; `doctors` = the department's doctors' `facts()`; clear the filter; state unchanged.
  - **Pick**: `index` is 1-based against `offered`; out of range -> `reoffer`. `description` matches a slot when the doctor's last name is a word in it, or the slot's `time_label()` appears with word boundaries; exactly one match -> CONFIRM_SLOT, otherwise `reoffer`.
  - **More**: next `offer_n` not in `shown`; nothing left -> `reoffer` the current set.
  - **Windows** reply replaces `self.windows`; **soonest** sets `windows=[]` and `doctor_filter=None` (the only way the filter is dropped).
  - **FAQ** values: `soonest` = `soonest(department, None).label()`, `dept`, `address="100 Hospital Way"`, and for `np_pa` the NP's name. `urgency` and `waitlist` -> `offered=[department soonest]`; `np_pa` -> `offered=[soonest(department, DoctorFilter(role="NP"))]`, or topic `np_pa_none` and keep the offers when the department has no NP; `fasting` -> `windows=[Window("any", "morning")]` and a new query. Those four set state OFFER. Other topics keep state and `slots`.
  - **Ask doctors**: `doctors` = department's `facts()`, `note=None`; state unchanged.

- [ ] **Step 1: Add helpers** under `# helpers` in `tests/test_conversation.py`

```python
PATEL_MON_8 = "Mon Dec 7, 8:00 AM with Dr. Anil Patel"
LOPEZ_FRI_9 = "Fri Dec 11, 9:00 AM with Dr. Maria Lopez"
CHEN_TUE_8 = "Tue Dec 8, 8:00 AM with Dr. Emily Chen"


def times(**over):
    data = dict(windows=(), soonest=False, doctor_filter=None, ask_doctors=False, faq_topic=None, cancel=False)
    data.update(over)
    return TimesReply(**data)


def reply(kind, **over):
    data = dict(kind=kind, index=None, description=None, windows=(), doctor_filter=None, faq_topic=None)
    data.update(over)
    return OfferReply(**data)


def drive_to_times(booking, department, script=(), **kw):
    """A conversation already in COLLECT_TIMES for `department`, patient Jane Doe (turn 1 used)."""
    intake = [Complaint(department, None), Confirm("yes", None), NameReply("Jane Doe", False)]
    conv, heard = make_conv(booking, intake + list(script), **kw)
    for text in ("my complaint", "yes", "Jane Doe"):
        conv.handle(text)
    assert conv.state == State.COLLECT_TIMES
    return conv, heard
```

- [ ] **Step 2: Write the failing tests** (append to `tests/test_conversation.py`)

```python
# ====================================================================== negotiation
class TestTimes:
    def test_windows_offer_three(self, booking):
        conv, _ = drive_to_times(booking, "Orthopedics", [times(windows=(Window("tue", "morning"),))])
        turn = conv.handle("Tuesday morning")
        assert (turn.state, turn.kind, turn.data["widened"]) == (State.OFFER, "offer", False)
        assert turn.data["slots"] == [CHEN_TUE_8, "Tue Dec 8, 8:15 AM with Dr. Emily Chen",
                                      "Tue Dec 8, 8:30 AM with Dr. Emily Chen"]

    def test_first_available(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(soonest=True)])
        assert conv.handle("what's your first available?").data["slots"][0] == PATEL_MON_8

    @pytest.mark.parametrize("window", [Window("sat", "any"), Window("any", "evening")])
    def test_empty_window_is_said_and_widened(self, booking, window):
        conv, _ = drive_to_times(booking, "Neurology", [times(windows=(window,))])
        turn = conv.handle("Saturdays? or after 5?")
        assert turn.data["widened"] is True and turn.data["slots"][0] == PATEL_MON_8

    def test_unclear_times_reasks(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times()])
        turn = conv.handle("hmm")
        assert (turn.state, turn.kind) == (State.COLLECT_TIMES, "reask")

    def test_never_mind_says_goodbye(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(cancel=True)])
        assert conv.handle("forget it").text == MSG_GOODBYE


class TestPicking:
    def test_pick_by_number(self, booking):
        conv, _ = drive_to_times(booking, "Orthopedics",
                                 [times(windows=(Window("tue", "morning"),)), reply("pick", index=2)])
        conv.handle("Tuesday morning")
        turn = conv.handle("the second one")
        assert (turn.state, turn.data["slot"]) == (State.CONFIRM_SLOT, "Tue Dec 8, 8:15 AM with Dr. Emily Chen")

    def test_pick_by_time(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(soonest=True), reply("pick", description="the 8:15 one")])
        conv.handle("first available")
        assert conv.handle("8:15").data["slot"] == "Mon Dec 7, 8:15 AM with Dr. Anil Patel"

    @pytest.mark.parametrize("pick", [
        reply("pick", index=7),
        reply("pick", index=0),
        reply("pick", description="the one with Dr. Patel"),   # matches all three
        reply("pick", description="the Friday one"),            # matches none
        reply("unclear"),
    ])
    def test_bad_pick_reoffers_same_slots(self, booking, pick):
        conv, _ = drive_to_times(booking, "Neurology", [times(soonest=True), pick])
        first = conv.handle("first available").data["slots"]
        turn = conv.handle("that one")
        assert (turn.state, turn.kind, turn.data["slots"]) == (State.OFFER, "reoffer", first)

    def test_none_of_those_asks_again(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(soonest=True), reply("reject_all")])
        conv.handle("first available")
        turn = conv.handle("none of those")
        assert (turn.state, turn.kind) == (State.COLLECT_TIMES, "ask_times")

    def test_more_gives_the_next_three(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(soonest=True), reply("more")])
        first = conv.handle("first available").data["slots"]
        later = conv.handle("anything later?").data["slots"]
        assert len(later) == 3 and not set(later) & set(first)

    def test_more_skips_nobody_at_the_same_time(self, booking):
        # Primary Care opens with Kim 8:00, Okafor 8:00, Kim 8:15; Okafor 8:15 must come next
        conv, _ = drive_to_times(booking, "Primary Care", [times(soonest=True), reply("more")])
        conv.handle("first available")
        assert conv.handle("later?").data["slots"][0] == "Mon Dec 7, 8:15 AM with James Okafor"

    def test_more_when_nothing_is_left_reoffers(self, booking):
        # Cardiology Tuesday mornings: 30 slots over two weeks = the first offer + 9 pages
        script = [times(windows=(Window("tue", "morning"),))] + [reply("more")] * 10
        conv, _ = drive_to_times(booking, "Cardiology", script, max_turns=100)
        conv.handle("Tuesday morning")
        kinds = [conv.handle("more?").kind for _ in range(10)]
        assert kinds == ["offer"] * 9 + ["reoffer"]

    def test_new_windows_replace_old_ones(self, booking):
        conv, _ = drive_to_times(booking, "Orthopedics", [times(windows=(Window("tue", "morning"),)),
                                                          reply("windows", windows=(Window("wed", "afternoon"),))])
        conv.handle("Tuesday morning")
        turn = conv.handle("actually Wednesday afternoon")
        assert all(s.startswith("Wed Dec 9") for s in turn.data["slots"])
        assert conv.windows == [Window("wed", "afternoon")]


class TestDoctorChoice:
    def test_preferred_doctor_much_later_states_the_trade_off(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(doctor_filter=DoctorFilter(gender="F"))])
        turn = conv.handle("a female doctor, please")
        assert (turn.state, turn.kind) == (State.OFFER, "trade_off")
        assert (turn.data["preferred"], turn.data["soonest"]) == (LOPEZ_FRI_9, PATEL_MON_8)

    def test_waiting_for_the_preferred_doctor_keeps_her(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(doctor_filter=DoctorFilter(gender="F")),
                                                        reply("pick", description="I'll wait for Dr. Lopez")])
        conv.handle("a female doctor")
        assert conv.handle("I'll wait").data["slot"] == LOPEZ_FRI_9

    def test_only_whoever_is_soonest_drops_the_preference(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(doctor_filter=DoctorFilter(gender="F")), reply("soonest")])
        conv.handle("a female doctor")
        turn = conv.handle("whoever is soonest is fine")
        assert conv.doctor_filter is None and turn.data["slots"][0] == PATEL_MON_8

    def test_no_trade_off_within_two_days(self, booking):
        conv, _ = drive_to_times(booking, "Orthopedics", [times(doctor_filter=DoctorFilter(name="Lee"))])
        turn = conv.handle("Dr. Lee please")    # Lee Mon 1:00 PM vs Chen Mon 8:00 AM
        assert turn.kind == "offer" and turn.data["slots"][0] == "Mon Dec 7, 1:00 PM with Dr. David Lee"

    def test_doctor_in_another_department(self, booking):
        conv, _ = drive_to_times(booking, "Orthopedics", [times(doctor_filter=DoctorFilter(name="Haddad"))])
        turn = conv.handle("Dr. Haddad")
        assert (turn.state, turn.kind, turn.data["note"]) == (State.COLLECT_TIMES, "doctors", "other_department")
        assert [d.split(",")[0] for d in turn.data["doctors"]] == ["Dr. Emily Chen", "Dr. David Lee"]
        assert conv.department == "Orthopedics" and conv.doctor_filter is None

    def test_nobody_matches(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(doctor_filter=DoctorFilter(language="Mandarin"))])
        turn = conv.handle("someone who speaks Mandarin")
        assert (turn.kind, turn.data["note"], len(turn.data["doctors"])) == ("doctors", "no_match", 2)

    def test_who_handles_reads_facts_only(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(ask_doctors=True)])
        turn = conv.handle("who handles migraines?")
        assert turn.data["doctors"][0] == "Dr. Maria Lopez, MD, speaks English and Spanish, focus: migraine, concussion"
        assert turn.data["note"] is None and conv.state == State.COLLECT_TIMES


class TestSideQuestions:
    def test_answers_and_keeps_the_offers(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(soonest=True),
                                                        reply("ask_faq", faq_topic="visit_length"),
                                                        reply("ask_faq", faq_topic="cancel_policy")])
        first = conv.handle("first available").data["slots"]
        a = conv.handle("how long is it?")
        b = conv.handle("is there a cancel fee?")
        assert (a.kind, a.data["answer"], a.data["slots"]) == ("faq", "Appointments are 30 minutes.", first)
        assert b.data["answer"] == "No fee with 24 hours' notice." and conv.state == State.OFFER

    def test_before_any_offer(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(faq_topic="insurance")])
        turn = conv.handle("do you take my insurance?")
        assert (turn.kind, turn.data["slots"], conv.state) == ("faq", [], State.COLLECT_TIMES)

    def test_urgency_points_to_911_and_offers_the_soonest(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(windows=(Window("fri", "any"),)),
                                                        reply("ask_faq", faq_topic="urgency")])
        conv.handle("Fridays")
        turn = conv.handle("it's getting worse, nothing sooner?")
        assert "911" in turn.data["answer"] and turn.data["slots"] == [PATEL_MON_8]

    def test_nurse_practitioner(self, booking):
        conv, _ = drive_to_times(booking, "Primary Care", [times(soonest=True), reply("ask_faq", faq_topic="np_pa")])
        conv.handle("first available")
        assert conv.handle("can I see the NP?").data["slots"] == ["Mon Dec 7, 8:00 AM with James Okafor"]

    def test_no_nurse_practitioner_in_the_department(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(soonest=True), reply("ask_faq", faq_topic="np_pa")])
        first = conv.handle("first available").data["slots"]
        turn = conv.handle("can I see the NP?")
        assert "Neurology" in turn.data["answer"] and turn.data["slots"] == first

    def test_fasting_offers_mornings(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(windows=(Window("mon", "afternoon"),)),
                                                        reply("ask_faq", faq_topic="fasting")])
        conv.handle("Monday afternoon")
        turn = conv.handle("do I need to fast?")
        assert turn.data["slots"][0] == PATEL_MON_8 and conv.windows == [Window("any", "morning")]
```

- [ ] **Step 3: Run `./check.sh tests/test_conversation.py`** — Expected: the Task 8 classes pass; the new classes FAIL with `NotImplementedError`.
- [ ] **Step 4: Implement COLLECT_TIMES and OFFER** per the rules above.
- [ ] **Step 5: Run `./check.sh`** — Expected: all passed.
- [ ] **Step 6: Commit** `feat: slot negotiation, doctor choice, side questions`

---

### Task 10: Conversation agent, part 3: confirm, book, failures, budget, trace

**Files:**
- Modify: `booking/conversation.py`, `tests/test_conversation.py` (add helpers, add classes)

**Interfaces:**
- Consumes: Task 9; `BookResult`, `ToolTimeout` (Task 4).
- Produces kinds: `booked` (`slot`, `appt_id`; phrased), `slot_taken` (`slots`, `question`). Idempotency key `f"{session_id}:{slot_id}"`, identical on every retry.
- Rules: CONFIRM_SLOT calls `confirm(text, ())`. `yes` -> `book` up to 3 attempts; each `ToolTimeout` emits `retry` and tries again with the same key; 3 timeouts -> DEFERRED `callback`. `booked` -> BOOKED (terminal), `booking_id` set. `slot_taken` -> add to `rejected`, re-query, kind `slot_taken`, state OFFER. `unknown_slot` -> emit `error`, DEFERRED `callback`. `no` -> add `chosen` to `rejected`, re-query, OFFER. `unclear` -> `reask`, never books. `cancel` -> DEFERRED `cancel`. Turn budget: from the name turn on, every `handle` after the red-flag check increments a counter; when it exceeds `max_turns` -> DEFERRED `callback` before calling any understand tool.

- [ ] **Step 1: Add helpers** under `# helpers`

```python
PATEL_KEY = "sess1:d04:2026-12-07T08:00:00"


class FakeBook:
    """Wraps a real book tool. Can time out AFTER committing (the nasty case), or always."""

    def __init__(self, real, timeouts_after_commit=0, always_timeout=False):
        self.real = real
        self.keys = []
        self.timeouts_after_commit = timeouts_after_commit
        self.always_timeout = always_timeout

    def __call__(self, slot_id, key, patient):
        self.keys.append(key)
        if self.always_timeout:
            raise ToolTimeout()
        result = self.real(slot_id, key, patient)
        if self.timeouts_after_commit > 0:
            self.timeouts_after_commit -= 1
            raise ToolTimeout()
        return result


def drive_to_confirm(booking, script=(), **kw):
    """A conversation in CONFIRM_SLOT on Patel, Mon Dec 7 8:00, patient Jane Doe."""
    conv, heard = drive_to_times(booking, "Neurology", [times(soonest=True), reply("pick", index=1)] + list(script), **kw)
    conv.handle("first available")
    conv.handle("the first one")
    assert conv.state == State.CONFIRM_SLOT
    return conv, heard
```

- [ ] **Step 2: Write the failing tests** (append)

```python
# ====================================================================== booking
class TestConfirmAndBook:
    def test_read_back_names_doctor_day_time_and_department(self, booking):
        conv, _ = drive_to_times(booking, "Neurology", [times(soonest=True), reply("pick", index=1)])
        conv.handle("first available")
        turn = conv.handle("the first one")
        assert (turn.kind, turn.data["slot"], turn.data["department"]) == ("confirm_slot", PATEL_MON_8, "Neurology")

    def test_yes_books(self, booking, booking_tools):
        conv, _ = drive_to_confirm(booking, [Confirm("yes", None)])
        turn = conv.handle("yes")
        assert (turn.state, turn.kind, turn.data["appt_id"]) == (State.BOOKED, "booked", "A0002")
        row = booking_tools.load_appointments()[-1]
        assert (row.doctor_id, row.patient, row.key) == ("d04", "Jane Doe", PATEL_KEY)

    def test_no_drops_that_slot_and_reoffers(self, booking):
        conv, _ = drive_to_confirm(booking, [Confirm("no", None)])
        turn = conv.handle("no")
        assert turn.state == State.OFFER and PATEL_MON_8 not in turn.data["slots"]
        assert "d04:2026-12-07T08:00:00" in conv.rejected

    def test_rejected_slot_is_never_offered_again(self, booking):
        conv, _ = drive_to_confirm(booking, [Confirm("no", None), reply("reject_all"), times(soonest=True)])
        conv.handle("no")
        conv.handle("none of those")
        assert PATEL_MON_8 not in conv.handle("first available").data["slots"]

    def test_unclear_never_books(self, booking, booking_tools):
        conv, _ = drive_to_confirm(booking, [Confirm("unclear", None)] * 3)
        for _ in range(3):
            turn = conv.handle("hmm, what about parking")
        assert turn.state == State.CONFIRM_SLOT
        assert len(booking_tools.load_appointments()) == 1

    def test_closed_after_booking(self, booking, booking_tools):
        conv, _ = drive_to_confirm(booking, [Confirm("yes", None)])
        conv.handle("yes")
        assert conv.handle("yes").text == MSG_CLOSED
        assert len(booking_tools.load_appointments()) == 2


class TestBookingFailures:
    def test_slot_taken_by_another_caller(self, booking, booking_tools):
        conv, _ = drive_to_confirm(booking, [Confirm("yes", None)])
        BookingAgent(booking_tools).book("d04:2026-12-07T08:00:00", "other-caller", "Sam")
        turn = conv.handle("yes")
        assert (turn.state, turn.kind) == (State.OFFER, "slot_taken")
        assert PATEL_MON_8 not in turn.data["slots"]
        assert len(booking_tools.load_appointments()) == 2

    def test_timeout_after_commit_never_double_books(self, booking, booking_tools):
        fake = FakeBook(booking.book, timeouts_after_commit=2)
        conv, _ = drive_to_confirm(booking, [Confirm("yes", None)], book=fake)
        assert conv.handle("yes").state == State.BOOKED
        assert fake.keys == [PATEL_KEY] * 3            # same idempotency key every retry
        assert len(booking_tools.load_appointments()) == 2

    def test_booking_keeps_timing_out_defers(self, booking, booking_tools):
        fake = FakeBook(booking.book, always_timeout=True)
        conv, _ = drive_to_confirm(booking, [Confirm("yes", None)], book=fake)
        assert conv.handle("yes").text == MSG_DEFER_CALLBACK
        assert len(fake.keys) == 3 and len(booking_tools.load_appointments()) == 1

    def test_unknown_slot_defers_and_traces_an_error(self, booking):
        events = []
        conv, _ = drive_to_confirm(booking, [Confirm("yes", None)], events=events,
                                   book=lambda slot_id, key, patient: BookResult("unknown_slot", None))
        assert conv.handle("yes").text == MSG_DEFER_CALLBACK
        assert any(e["event"] == "error" for e in events)


class TestTurnBudget:
    def test_thirteenth_turn_after_the_department_defers(self, booking):
        script = [times(soonest=True)] + [reply("ask_faq", faq_topic="visit_length")] * 11
        conv, _ = drive_to_times(booking, "Neurology", script)   # name was turn 1
        conv.handle("first available")                            # turn 2
        for _ in range(10):                                       # turns 3-12
            assert conv.handle("how long?").state == State.OFFER
        assert conv.handle("how long?").text == MSG_DEFER_CALLBACK  # turn 13


class TestTrace:
    def test_one_booking_turn(self, booking):
        events = []
        fake = FakeBook(booking.book, timeouts_after_commit=1)
        conv, _ = drive_to_confirm(booking, [Confirm("yes", None)], events=events, book=fake)
        events.clear()
        conv.handle("yes")
        calls = [(e["tool"], e["ok"]) for e in events if e["event"] == "tool_call"]
        assert calls == [("red_flag", True), ("confirm", True), ("book", False), ("book", True), ("phrase", True)]
        assert all("latency_ms" in e for e in events if e["event"] == "tool_call")
        assert all(e["session_id"] == "sess1" for e in events)
        turn = [e for e in events if e["event"] == "turn"][-1]
        assert (turn["state_before"], turn["state_after"], turn["kind"]) == ("CONFIRM_SLOT", "BOOKED", "booked")
```

- [ ] **Step 3: Run `./check.sh tests/test_conversation.py`** — Expected: new classes FAIL with `NotImplementedError`.
- [ ] **Step 4: Implement CONFIRM_SLOT, booking with retries, the turn budget and BOOKED.**
- [ ] **Step 5: Run `./check.sh`** — Expected: all passed.
- [ ] **Step 6: Commit** `feat: confirmation, idempotent booking, failure handling, turn budget`

---

### Task 11: Wiring, CLI, README

**Files:**
- Create: `booking/wiring.py`, `booking/cli.py`, `README.md`
- Test: `tests/test_wiring.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `build_tools(booking: BookingAgent, extractor: Extractor, faq: FAQ, phraser: Phraser) -> ConversationTools` (`red_flag=guard.check`; understand tools = the extractor's bound methods; schedule tools = the booking agent's bound methods; `faq=faq.answer`; `phrase=phraser.phrase`). The only place real implementations meet tool slots.
  - `build_conversation(data_dir: Path, complete: Complete, session_id: str, trace=None) -> Conversation` (`BookingAgent(csv_tools(data_dir))`, `Extractor(complete)`, `FAQ(data_dir / "faq.yaml")`, `Phraser(complete)`).
  - `python3 -m booking.cli [--data DIR]`: exits with a one-line message if `OPENROUTER_API_KEY` is unset; `session_id = uuid4().hex[:8]`; `trace=jsonl_sink(Path("traces") / f"{session_id}.jsonl")`; prints `agent: <greeting>`, loops `patient: ` input -> `agent: <text>`, stops when the state is BOOKED, DEFERRED or ESCALATED.

- [ ] **Step 1: Write the failing tests** in `tests/test_wiring.py`

```python
from dataclasses import fields
from datetime import datetime

from booking.booking_agent import BookingAgent, csv_tools
from booking.conversation import ConversationTools, State
from booking.db import read_appointments
from booking.extractor import Extractor
from booking.faq import FAQ
from booking.guard import check
from booking.llm import FakeLLM
from booking.phraser import Phraser
from booking.wiring import build_conversation, build_tools


class TestBuildTools:
    def test_every_tool_is_wired_to_the_right_agent(self, data_dir):
        booking = BookingAgent(csv_tools(data_dir))
        extractor, phraser = Extractor(FakeLLM([])), Phraser(FakeLLM([]))
        faq = FAQ(data_dir / "faq.yaml")
        tools = build_tools(booking, extractor, faq, phraser)
        assert all(callable(getattr(tools, f.name)) for f in fields(ConversationTools))
        assert tools.red_flag is check
        assert tools.book.__self__ is booking and tools.find_slots.__self__ is booking
        assert tools.classify_reply.__self__ is extractor
        assert tools.faq.__self__ is faq and tools.phrase.__self__ is phraser


class TestEndToEnd:
    def test_knee_to_booking_through_the_real_extractor_and_phraser(self, data_dir):
        llm = FakeLLM([
            '{"department": "Orthopedics", "non_booking": null}', "That sounds like Orthopedics. Shall I book you there?",
            '{"answer": "yes", "option": null}', "Who am I booking for?",
            '{"name": "Jane Doe", "for_someone_else": false}', "What days and times work for you?",
            '{"windows": [{"day": "tue", "part": "morning"}]}', "I have Tuesday at 8:00, 8:15 or 8:30 with Dr. Chen.",
            '{"kind": "pick", "index": 2}', "Tuesday at 8:15 with Dr. Chen. Shall I book it?",
            '{"answer": "yes", "option": null}', "You're booked. Goodbye.",
        ])
        conv = build_conversation(data_dir, llm, "e2e")
        for text in ["my knee hurts", "yes", "Jane Doe", "Tuesday morning", "the second one", "yes"]:
            turn = conv.handle(text)
        assert (turn.state, turn.text) == (State.BOOKED, "You're booked. Goodbye.")
        row = read_appointments(data_dir / "appointments.csv")[-1]
        assert (row.doctor_id, row.start, row.patient) == ("d05", datetime(2026, 12, 8, 8, 15), "Jane Doe")
        assert llm.responses == []
```

- [ ] **Step 2: Run `./check.sh tests/test_wiring.py`** — Expected: FAIL, `ModuleNotFoundError: No module named 'booking.wiring'`.
- [ ] **Step 3: Implement `booking/wiring.py` and `booking/cli.py`.**
- [ ] **Step 4: Run `./check.sh`** — Expected: all passed.
- [ ] **Step 5: Run the spec's verification scripts 2-8 by hand** with `python3 -m booking.cli`:
  - 2: knee -> Orthopedics -> yes -> name -> "Tuesday morning" -> "the second one" -> "yes"; new row in `data/appointments.csv`.
  - 3: "What's your first available?" -> "Saturdays?" (honest no, widened) -> "Tuesday or Thursday after 3" -> "none of those" -> "Wednesday works" -> "the first" -> "yes".
  - 4: headache -> Neurology -> "a female doctor who speaks Spanish?" -> trade-off stated -> "I'll wait for her" -> booked with Dr. Lopez. Again, answering "whoever is soonest" -> Dr. Patel.
  - 5: mid-offer "how long is the visit?" and "is there a cancel fee?" -> answers, same offers.
  - 6: two terminals pick the same slot -> the second gets `slot_taken`; one row.
  - 7: "chest pain" -> 911 line; the trace has one `tool_call`, `red_flag`.
  - 8: "I need a refill" -> another-team line.
  Where the extractor misreads (wrong kind or window), add an example to that prompt and re-run `./check.sh`.
- [ ] **Step 6: Write `README.md`** in the packet's voice: what it is; assumptions; setup (`python3 -m venv .venv && source .venv/bin/activate`, `pip install -r requirements.txt`, `export OPENROUTER_API_KEY=...`, optional `BOOKING_MODEL`); `./check.sh`; `python3 -m booking.cli`; **Agents and their tools** (the table from this plan, plus a 4-line example of swapping one tool with `dataclasses.replace`); the demo scripts; where traces go; known limitations (keyword-only guard, one booking per call, no cancel/reschedule); "Say out loud" (LLM proposes, code decides; why tools are plain callables; what the trace is for).
- [ ] **Step 7: Reset demo data** with `git checkout data/appointments.csv`.
- [ ] **Step 8: Commit** `feat: wiring, cli, readme`

---

### Task 12 (stretch): Browser voice

Only if Tasks 1-11 are done inside the 3 hours. `voice/tools.py`: `VoiceTools(transcribe: Callable[[bytes], str], speak: Callable[[str], bytes])`. `voice/server.py`: FastAPI `POST /turn` (`session_id`, `text` or an audio upload) -> `{text, audio_b64, state}`; sessions in a dict of `build_conversation(...)`; the server receives a `VoiceTools`, never a vendor client. `voice/static/index.html`: mic button (`MediaRecorder`), transcript list, `<audio>` playback. STT/TTS vendor chosen then; keys via env. One test: `POST /turn` with text, `VoiceTools(transcribe=lambda b: "my knee hurts", speak=lambda t: b"")` and a `FakeLLM`.

---

## Self-review notes

- Spec coverage: F1 Tasks 6, 8; F2 Tasks 4, 9; F3 Task 9; F4 Tasks 4, 9; F5 Task 9; F6 Tasks 5, 9; F7 Tasks 4, 10; F8 Tasks 5, 8; F9 Task 8; F10 Tasks 5, 8, 10. Agents-and-tools section of the spec: Tasks 3 (`BookingTools`), 5 (`complete`, `trace`), 8 (`ConversationTools`), 11 (`build_tools`), 12 (`VoiceTools`). Fixed texts in Global Constraints and Task 8. Verification 1-8 in Tasks 10-11.
- Type consistency: `Window`, `DoctorFilter`, `OfferedSlot`, `BookResult`, `ToolTimeout` defined once (Task 4). `find_slots` has 4 positional parameters everywhere (no `after`); pagination lives in the conversation (`shown`). Understand-tool names match between `ConversationTools`, `Extractor`, `ScriptedUnderstanding` and `build_tools`: `classify_department`, `extract_name`, `extract_times`, `classify_reply`, `confirm`.
- Seed facts used by tests: Patel Mon Dec 7 8:00 is Neurology's soonest; Lopez only Fridays (first Fri Dec 11 9:00, 4 days later -> trade-off); Lee Mon 1:00 PM vs Chen Mon 8:00 AM (no trade-off); Okafor is the only NP and shares 8:00 with Kim; Haddad works Tue/Thu mornings only (30 Tuesday-morning slots over two weeks); seed appointment Chen Tue Dec 8 9:00.
