# Voice Appointment-Booking Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A text (CLI) booking agent that routes a complaint to a department in one turn, negotiates a slot with the patient, and books it into a CSV, with red-flag escalation and fixed deferral scripts.

**Architecture:** A code-owned state machine (`conversation.py`) drives every turn. An LLM is used only to parse patient text into small validated dataclasses (`extractor.py`) and to word structured results (`phraser.py`). A deterministic booking agent (`booking_agent.py`) is the only thing that reads the schedule or writes appointments. All LLM calls go through one `LLM` protocol so tests run on a `FakeLLM`.

**Tech Stack:** Python 3.11+, `pytest`, `openai` SDK pointed at OpenRouter, `pyyaml`. No framework. CSV + YAML data files.

**Spec:** `docs/superpowers/specs/2026-12-03-voice-booking-agent-design.md`

## Global Constraints

- The LLM never writes to CSV, never chooses a department / slot / doctor; code validates every LLM output against enums and rejects anything outside them.
- No booking without an explicit `yes` at `CONFIRM_SLOT`. An `unclear` reply at any yes/no step never advances state.
- Red-flag guard runs on every turn before any LLM call; a match ends the call.
- Offers are sets of at most 3 slots, ordered by start time. 30-minute slots on a 15-minute grid.
- Parts of day: morning 08:00-12:00, afternoon 12:00-17:00, evening 17:00-20:00. Days `mon..sun` or `any`.
- Departments (exact strings): `Primary Care`, `Neurology`, `Orthopedics`, `ENT`, `Cardiology`.
- Demo horizon: 2 weeks starting Monday 2026-12-07. Day names resolve into that horizon.
- Turn budget: 12 patient turns after `CONFIRM_DEPT` without a booking -> DEFERRED. Preference-vs-speed threshold: 2 days.
- Env: `OPENROUTER_API_KEY` (never committed), `BOOKING_MODEL` (model slug). `pytest` must pass with neither set.
- Fixed scripts (verbatim):
  - ESCALATED: `This may be an emergency. Please hang up and call 911 now. Goodbye.`
  - DEFERRED non-booking: `That's handled by another team, and I can only book new appointments. I'll pass your request along. Goodbye.`
  - DEFERRED callback: `I wasn't able to find a slot that works today. Our scheduling desk will call you back. Goodbye.`
- Commit after every task. Project is not yet a git repo; Task 1 creates it.

## Review Focus

1. Extractor returns a department or topic in different casing/whitespace (`"neurology "`): must normalize to the canonical string, not reject. (Task 6)
2. Patient picks an index beyond the offered set ("the third one" when 2 were offered): treated as `unclear`, no exception. (Task 9)
3. `more` when no further slots exist: say so and re-offer the last set, no exception. (Task 9)
4. `book()` with a malformed or stale `slot_id`: returns `unknown_slot`, never raises. (Task 4)
5. A red-flag phrase arriving mid-OFFER ("…what if I get chest pain?"): guard still fires in every state. (Task 8)

---

## File structure

```
pyproject.toml, requirements.txt, .gitignore, README.md
booking/__init__.py
booking/slots.py          kit-01 interval math: Span, Slot, Provider, merge_intervals, subtract, intersect, find_slots
booking/db.py             Doctor, Appointment, DEPARTMENTS, DAYS, resolve, load_doctors, load_schedule, load_appointments, append_appointment
booking/booking_agent.py  Window, DoctorFilter, OfferedSlot, BookResult, ToolTimeout, BookingAgent
booking/guard.py          RED_FLAGS, check
booking/faq.py            FAQ_TOPICS, FAQ
booking/llm.py            LLM protocol, OpenRouterLLM, FakeLLM
booking/extractor.py      Complaint, NameReply, TimesReply, OfferReply, Confirm, ExtractionError, Extractor
booking/phraser.py        Phraser, EchoPhraser
booking/trace.py          Trace
booking/conversation.py   State, Turn, MSG_*, Conversation
booking/cli.py            interactive loop
data/doctors.csv, data/schedule.csv, data/appointments.csv, data/faq.yaml
tests/test_slots.py, test_db.py, test_booking_agent.py, test_guard.py, test_faq.py, test_llm.py,
      test_extractor.py, test_phraser.py, test_conversation_intake.py, test_conversation_offers.py,
      test_conversation_booking.py, conftest.py
```

---

### Task 1: Project skeleton and seed data

**Files:**
- Create: `pyproject.toml`, `requirements.txt`, `.gitignore`, `README.md`, `booking/__init__.py`, `tests/conftest.py`
- Create: `data/doctors.csv`, `data/schedule.csv`, `data/appointments.csv`, `data/faq.yaml`

**Interfaces:**
- Produces: the data files every later task reads; `tests/conftest.py` fixture `data_dir(tmp_path)` that copies `data/` into `tmp_path` and returns it (so tests never write the real CSVs).

- [ ] **Step 1: `git init`, write `pyproject.toml` (`[tool.pytest.ini_options] testpaths = ["tests"]`), `requirements.txt` (`openai>=1.0`, `pyyaml`, `pytest`), `.gitignore` (`.venv/`, `__pycache__/`, `.env`, `*.jsonl`)**

- [ ] **Step 2: Write `data/doctors.csv`** — header `doctor_id,name,department,role,gender,languages,focus`, rows:

```
d01,Dr. Sarah Kim,Primary Care,MD,F,English;Korean,general; preventive care
d02,Dr. James Okafor,Primary Care,NP,M,English,general; chronic conditions
d03,Dr. Maria Lopez,Neurology,MD,F,English;Spanish,migraine; concussion
d04,Dr. Anil Patel,Neurology,MD,M,English,epilepsy; movement disorders
d05,Dr. Emily Chen,Orthopedics,MD,F,English;Mandarin,knee; sports injuries
d06,Dr. David Lee,Orthopedics,MD,M,English,spine; joint replacement
d07,Dr. Hannah Weiss,ENT,MD,F,English,sinus; hearing
d08,Dr. Omar Haddad,Cardiology,MD,M,English;Arabic,palpitations; blood pressure
```

- [ ] **Step 3: Write `data/schedule.csv`** — header `doctor_id,day,start,end,type`. Weekday hours only, no evenings:
  - d01, d05, d07: mon-fri 08:00-17:00 working
  - d02: mon-fri 08:00-12:00 working
  - d03: fri 09:00-15:00 working (only day; makes the trade-off test fire)
  - d04: mon-fri 08:00-17:00 working; tue 12:00-13:00 blocked
  - d06: mon, wed, fri 13:00-17:00 working
  - d08: tue, thu 08:00-12:00 working

- [ ] **Step 4: Write `data/appointments.csv`** — header `appt_id,doctor_id,start,end,patient,key` and one seed row `A0001,d05,2026-12-08T09:00:00,2026-12-08T09:30:00,Seed Patient,seed-1`.

- [ ] **Step 5: Write `data/faq.yaml`** — one key per topic in the spec §3.3 table with the answer text verbatim: `waitlist, visit_length, arrival, fasting, cancel_policy, insurance, new_patients, referral, location, video_visit, np_pa, bundle, urgency, same_doctor, who_took_over`. Templates may use `{soonest}`, `{dept}`, `{address}`. `insurance`/`new_patients`/`referral` share the same text; `same_doctor`/`who_took_over` share the same text. Address value: `100 Hospital Way`.

- [ ] **Step 6: Write `tests/conftest.py`** with fixture `data_dir(tmp_path) -> Path` copying `data/*` into `tmp_path`.

- [ ] **Step 7: Run `pytest -q`** — Expected: `no tests ran`, exit 0 (collection works).

- [ ] **Step 8: Commit** `chore: project skeleton and seed data`

---

### Task 2: Interval math (`slots.py`)

**Files:**
- Create: `booking/slots.py`
- Test: `tests/test_slots.py`

**Interfaces:**
- Produces: `Span = tuple[datetime, datetime]`; `Slot(start, provider_id, end)` frozen dataclass; `Provider(provider_id, working: list[Span], booked: list[Span])`; `merge_intervals(spans) -> list[Span]`; `subtract(working, busy) -> list[Span]`; `intersect(a, b) -> list[Span]`; `find_slots(providers, duration_min, n, earliest, step_min=15) -> list[Slot]` (first n across providers ordered by `(start, provider_id)`, starts aligned to `step_min` from midnight).

- [ ] **Step 1: Write failing tests**

```python
D = lambda h, m=0: datetime(2026, 12, 7, h, m)
def test_merge_touching_and_overlapping(): assert merge_intervals([(D(9),D(10)),(D(10),D(11)),(D(10,30),D(12))]) == [(D(9),D(12))]
def test_subtract_middle_split(): assert subtract([(D(9),D(12))],[(D(10),D(10,30))]) == [(D(9),D(10)),(D(10,30),D(12))]
def test_intersect(): assert intersect([(D(8),D(17))],[(D(12),D(20))]) == [(D(12),D(17))]
def test_intersect_disjoint_empty(): assert intersect([(D(8),D(12))],[(D(13),D(17))]) == []
def test_find_slots_aligned_and_ordered():
    p = [Provider("b",[(D(9,5),D(10))]), Provider("a",[(D(9),D(10))])]
    out = find_slots(p, 30, 3, D(0))
    assert [(s.start, s.provider_id) for s in out] == [(D(9),"a"),(D(9,15),"a"),(D(9,15),"b")]
def test_find_slots_skips_booked(): assert find_slots([Provider("a",[(D(9),D(10))],[(D(9),D(9,30))])], 30, 5, D(0))[0].start == D(9,30)
```

- [ ] **Step 2: Run `pytest tests/test_slots.py -v`** — Expected: FAIL, `ModuleNotFoundError: booking.slots`.

- [ ] **Step 3: Implement `booking/slots.py`** — port `Span, Slot, Provider, merge_intervals, subtract, _align_up, _provider_slots, find_slots` verbatim from `/Users/georgialiu/Github/hippocratic-onsite-packet/01-booking-agent/solution/booking.py` lines 19-103. Add `intersect(a, b)`: merge both, two-pointer sweep, keep `(max(starts), min(ends))` where positive.

- [ ] **Step 4: Run `pytest tests/test_slots.py -v`** — Expected: 6 PASS.

- [ ] **Step 5: Commit** `feat: interval math ported from kit 01 plus intersect`

---

### Task 3: CSV data layer (`db.py`)

**Files:**
- Create: `booking/db.py`
- Test: `tests/test_db.py`

**Interfaces:**
- Consumes: `Provider`, `Span` from Task 2.
- Produces:
  - `DEPARTMENTS = ("Primary Care","Neurology","Orthopedics","ENT","Cardiology")`, `DAYS = ("mon","tue","wed","thu","fri","sat","sun")`, `WEEK_START = date(2026,12,7)`, `HORIZON_WEEKS = 2`
  - `Doctor(doctor_id, name, department, role, gender, languages: tuple[str,...], focus: tuple[str,...])` frozen
  - `Appointment(appt_id, doctor_id, start: datetime, end: datetime, patient, key)` frozen
  - `resolve(day: str, hhmm: str, week: int = 0, week_start=WEEK_START) -> datetime`
  - `load_doctors(path) -> list[Doctor]`
  - `load_schedule(path, week_start=WEEK_START, horizon_weeks=HORIZON_WEEKS) -> dict[str, Provider]` (working spans for every week in the horizon; `blocked` rows go into `Provider.booked`)
  - `load_appointments(path) -> list[Appointment]`; `append_appointment(path, appt) -> None`

- [ ] **Step 1: Write failing tests**

```python
def test_resolve_tuesday_week0_and_week1():
    assert resolve("tue","09:00") == datetime(2026,12,8,9); assert resolve("tue","09:00",week=1) == datetime(2026,12,15,9)
def test_load_doctors_splits_lists(data_dir):
    d = {x.doctor_id: x for x in load_doctors(data_dir/"doctors.csv")}
    assert len(d) == 8 and d["d03"].languages == ("English","Spanish") and d["d05"].focus == ("knee","sports injuries")
def test_load_schedule_two_weeks_and_blocked(data_dir):
    s = load_schedule(data_dir/"schedule.csv")
    assert len(s["d03"].working) == 2 and s["d03"].working[0][0] == datetime(2026,12,11,9)
    assert (datetime(2026,12,8,12), datetime(2026,12,8,13)) in s["d04"].booked
def test_appointments_roundtrip(data_dir):
    p = data_dir/"appointments.csv"; a = Appointment("A0002","d01",datetime(2026,12,7,8),datetime(2026,12,7,8,30),"Pat","k")
    append_appointment(p, a); assert load_appointments(p)[-1] == a and len(load_appointments(p)) == 2
```

- [ ] **Step 2: Run `pytest tests/test_db.py -v`** — Expected: FAIL, module not found.

- [ ] **Step 3: Implement `booking/db.py`** with the interfaces above. Use `csv.DictReader`/`DictWriter`; ISO 8601 for datetimes; `languages`/`focus` split on `;` and stripped.

- [ ] **Step 4: Run `pytest tests/test_db.py -v`** — Expected: 4 PASS.

- [ ] **Step 5: Commit** `feat: csv data layer`

---

### Task 4: Booking agent (`booking_agent.py`)

**Files:**
- Create: `booking/booking_agent.py`
- Test: `tests/test_booking_agent.py`

**Interfaces:**
- Consumes: Task 2 (`find_slots`, `intersect`, `Provider`), Task 3 (loaders, `Doctor`, `Appointment`, `resolve`, `DAYS`).
- Produces:
  - `PARTS = {"morning": ("08:00","12:00"), "afternoon": ("12:00","17:00"), "evening": ("17:00","20:00"), "any": ("00:00","23:59")}`
  - `Window(day: str, part: str)` frozen; `day in DAYS or "any"`, `part in PARTS`
  - `DoctorFilter(name=None, gender=None, language=None, role=None)` frozen
  - `OfferedSlot(slot_id: str, doctor: Doctor, start: datetime, end: datetime)` frozen; `slot_id == f"{doctor_id}:{start.isoformat()}"`
  - `BookResult(status: str, appt_id: str | None)`; status in `("booked","slot_taken","unknown_slot")`
  - `class ToolTimeout(Exception)`
  - `BookingAgent(doctors_csv, schedule_csv, appointments_csv, slot_min=30, step_min=15)` with
    `list_doctors(department, doctor_filter=None) -> list[Doctor]`,
    `find_slots(department, windows: list[Window], n, doctor_filter=None, after=None) -> list[OfferedSlot]`,
    `soonest(department, doctor_filter=None) -> OfferedSlot | None`,
    `book(slot_id, idempotency_key, patient) -> BookResult`.
- Matching rules: `name` case-insensitive substring of `Doctor.name`; `language` case-insensitive membership; `gender`/`role` exact case-insensitive. `windows=[]` means any time. `find_slots` re-reads `appointments.csv` on every call; `book` re-reads before writing.

- [ ] **Step 1: Write failing tests**

```python
@pytest.fixture
def agent(data_dir): return BookingAgent(data_dir/"doctors.csv", data_dir/"schedule.csv", data_dir/"appointments.csv")
def test_list_doctors_filters(agent):
    assert [d.doctor_id for d in agent.list_doctors("Neurology")] == ["d03","d04"]
    assert [d.doctor_id for d in agent.list_doctors("Neurology", DoctorFilter(gender="f"))] == ["d03"]
    assert [d.doctor_id for d in agent.list_doctors("Neurology", DoctorFilter(language="spanish"))] == ["d03"]
    assert [d.doctor_id for d in agent.list_doctors("Orthopedics", DoctorFilter(name="patel"))] == []
    assert [d.doctor_id for d in agent.list_doctors("Primary Care", DoctorFilter(role="NP"))] == ["d02"]
def test_find_slots_tuesday_morning_ortho(agent):
    out = agent.find_slots("Orthopedics", [Window("tue","morning")], 3)
    assert [s.start for s in out] == [datetime(2026,12,8,8), datetime(2026,12,8,8,15), datetime(2026,12,8,8,30)]
    assert all(s.doctor.doctor_id == "d05" for s in out) and out[0].slot_id == "d05:2026-12-08T08:00:00"
def test_find_slots_excludes_seed_appointment(agent):
    starts = [s.start for s in agent.find_slots("Orthopedics", [Window("tue","morning")], 50)]
    assert datetime(2026,12,8,9) not in starts and datetime(2026,12,8,9,15) not in starts
def test_find_slots_after_paginates(agent):
    first = agent.find_slots("Orthopedics", [Window("tue","morning")], 3)
    nxt = agent.find_slots("Orthopedics", [Window("tue","morning")], 3, after=first[-1].start)
    assert nxt[0].start > first[-1].start
def test_find_slots_empty_for_weekend_and_evening(agent):
    assert agent.find_slots("Neurology", [Window("sat","any")], 3) == []
    assert agent.find_slots("Neurology", [Window("any","evening")], 3) == []
def test_soonest_with_and_without_filter(agent):
    assert agent.soonest("Neurology").start == datetime(2026,12,7,8)
    assert agent.soonest("Neurology", DoctorFilter(gender="F")).start == datetime(2026,12,11,9)
    assert agent.soonest("Orthopedics", DoctorFilter(name="haddad")) is None
def test_book_idempotent_then_taken(agent):
    s = agent.find_slots("Neurology", [], 1)[0]
    r1 = agent.book(s.slot_id, "sess:1", "Pat"); r2 = agent.book(s.slot_id, "sess:1", "Pat"); r3 = agent.book(s.slot_id, "other", "Sam")
    assert r1.status == "booked" and r2 == r1 and r3.status == "slot_taken"
    assert len(load_appointments(agent.appointments_csv)) == 2
    assert s.slot_id not in [x.slot_id for x in agent.find_slots("Neurology", [], 5)]
def test_book_unknown_slot_never_raises(agent):
    assert agent.book("garbage", "k", "P").status == "unknown_slot"
    assert agent.book("d04:2026-12-07T03:00:00", "k", "P").status == "unknown_slot"
def test_two_agents_same_files_second_is_taken(data_dir):
    a = BookingAgent(data_dir/"doctors.csv", data_dir/"schedule.csv", data_dir/"appointments.csv"); b = BookingAgent(*[data_dir/f for f in ("doctors.csv","schedule.csv","appointments.csv")])
    s = a.find_slots("ENT", [], 1)[0]; assert b.book(s.slot_id, "b", "B").status == "booked"; assert a.book(s.slot_id, "a", "A").status == "slot_taken"
```

- [ ] **Step 2: Run `pytest tests/test_booking_agent.py -v`** — Expected: FAIL, module not found.

- [ ] **Step 3: Implement `booking/booking_agent.py`.** `find_slots`: for each doctor matching department+filter, build `Provider(working=intersect(schedule.working, window_spans), booked=schedule.booked + appointment spans)`, call kit `find_slots(providers, slot_min, n, earliest=after or week_start)`, drop slots with `start <= after`, map to `OfferedSlot`. Window spans: for each week in the horizon and each day (all 7 if `any`), `(resolve(day, part_start, week), resolve(day, part_end, week))`. `book`: parse `slot_id` (`unknown_slot` on parse failure or unknown doctor or slot not in the current free set for that doctor), return existing appointment if `key` matches, `slot_taken` if any appointment overlaps, else append `Appointment(appt_id=f"A{len+1:04d}", ...)`.

- [ ] **Step 4: Run `pytest tests/test_booking_agent.py -v`** — Expected: 9 PASS.

- [ ] **Step 5: Commit** `feat: deterministic booking agent`

---

### Task 5: Guard, FAQ, trace, LLM client

**Files:**
- Create: `booking/guard.py`, `booking/faq.py`, `booking/trace.py`, `booking/llm.py`
- Test: `tests/test_guard.py`, `tests/test_faq.py`, `tests/test_llm.py`

**Interfaces:**
- Produces:
  - `guard.RED_FLAGS: list[str]` regexes; `guard.check(text) -> str | None` (matched pattern or None). Patterns: kit 01 list (`chest (pain|hurts?|tight)`, `can'?t breathe`, `cannot breathe`, `trouble breathing`, `kill myself`, `suicid`, `overdos`, `stroke`, `unconscious`, `severe bleeding`) plus `worst headache`, `slurred speech`, `(weak|numb)\w* on (one|my left|my right) side`, `(lost|losing) (my )?vision`, `coughing (up )?blood`, `(passed out|fainted|fainting)`.
  - `faq.FAQ_TOPICS` tuple of the 15 topic keys; `faq.FAQ(path)` with `.render(topic, **vars) -> str` (`str.format` on the template; `KeyError` -> `ValueError`).
  - `trace.Trace(path: Path | None = None, session_id: str = "")` with `.emit(event: str, **fields) -> dict` (adds `ts`, `session_id`; appends to `.events` list; writes a JSON line when `path` is set).
  - `llm.LLM` Protocol: `complete(system: str, user: str, max_tokens: int) -> str`. `llm.OpenRouterLLM(model: str | None = None, api_key: str | None = None)`: `openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key or os.environ["OPENROUTER_API_KEY"])`; `model = model or os.environ.get("BOOKING_MODEL", DEFAULT_MODEL)`; `chat.completions.create(model=..., messages=[{"role":"system",...},{"role":"user",...}], max_tokens=..., temperature=0)`; returns `choices[0].message.content`. `llm.FakeLLM(responses: list[str])` with `.calls: list[tuple[str, str]]`; pops responses in order; raises `AssertionError("FakeLLM exhausted")` when empty.

- [ ] **Step 1: Write failing tests**

```python
@pytest.mark.parametrize("t", ["I have chest pain", "worst headache of my life", "my speech is slurred speech", "I passed out twice", "I can't breathe", "no chest pain, just a cough"])
def test_guard_matches(t): assert check(t) is not None
@pytest.mark.parametrize("t", ["my knee hurts", "Tuesday morning works", "do you have a female doctor"])
def test_guard_passes(t): assert check(t) is None
def test_faq_topics_and_render(data_dir):
    f = FAQ(data_dir/"faq.yaml"); assert set(FAQ_TOPICS) <= set(f.topics)
    assert f.render("visit_length") == "Appointments are 30 minutes."
    assert "Tue" in f.render("waitlist", soonest="Tue Dec 8, 8:00 AM")
    with pytest.raises(ValueError): f.render("location")   # missing {address}
def test_fake_llm_records_and_exhausts():
    f = FakeLLM(["a"]); assert f.complete("s","u",10) == "a" and f.calls == [("s","u")]
    with pytest.raises(AssertionError): f.complete("s","u",10)
def test_openrouter_reads_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY","k"); monkeypatch.setenv("BOOKING_MODEL","x/y")
    assert OpenRouterLLM().model == "x/y"
def test_trace_memory_and_file(tmp_path):
    t = Trace(tmp_path/"t.jsonl", "s1"); t.emit("turn", state="TRIAGE")
    assert t.events[0]["session_id"] == "s1" and json.loads((tmp_path/"t.jsonl").read_text())["event"] == "turn"
```

- [ ] **Step 2: Run `pytest tests/test_guard.py tests/test_faq.py tests/test_llm.py -v`** — Expected: FAIL, modules not found.

- [ ] **Step 3: Implement the four modules.** For `DEFAULT_MODEL`, run `curl -s https://openrouter.ai/api/v1/models | python3 -c "import json,sys;[print(m['id']) for m in json.load(sys.stdin)['data'] if m['id'].startswith('anthropic/claude') and 'sonnet' in m['id']]"` and set it to the newest Claude Sonnet slug listed.

- [ ] **Step 4: Run the three test files** — Expected: all PASS.

- [ ] **Step 5: Live smoke call (needs the key in the shell, not in the repo):** `python -c "from booking.llm import OpenRouterLLM as L; print(L().complete('Reply with the single word OK.','hi',5))"` — Expected: prints `OK`. If it fails with 401/404, fix key or slug before continuing.

- [ ] **Step 6: Commit** `feat: guard, faq, trace, openrouter llm client`

---

### Task 6: Extractor (`extractor.py`)

**Files:**
- Create: `booking/extractor.py`
- Test: `tests/test_extractor.py`

**Interfaces:**
- Consumes: `LLM`/`FakeLLM` (Task 5), `Window`, `DoctorFilter`, `OfferedSlot` (Task 4), `DEPARTMENTS` (Task 3), `FAQ_TOPICS` (Task 5).
- Produces (all frozen dataclasses; every method raises `ExtractionError` on invalid JSON or any value outside its enum):
  - `NON_BOOKING = ("refill","cancel","someone_else","billing","other")`
  - `Complaint(department: str | None, non_booking: str | None)`
  - `NameReply(name: str | None, for_someone_else: bool)`
  - `TimesReply(windows: tuple[Window,...], soonest: bool, doctor_filter: DoctorFilter | None, ask_doctors: bool, faq_topic: str | None, cancel: bool)`
  - `OFFER_KINDS = ("pick","reject_all","more","windows","soonest","doctor_filter","ask_doctors","ask_faq","cancel","unclear")`
  - `OfferReply(kind: str, index: int | None, description: str | None, windows: tuple[Window,...], doctor_filter: DoctorFilter | None, faq_topic: str | None)`
  - `Confirm(answer: str, option: str | None)`; `answer in ("yes","no","cancel","unclear")`; `option` validated against `options` when given
  - `Extractor(llm: LLM, departments=DEPARTMENTS, faq_topics=FAQ_TOPICS)` with `classify_department(text) -> Complaint`, `extract_name(text) -> NameReply`, `extract_windows(text) -> TimesReply`, `classify_reply(text, offered: list[OfferedSlot]) -> OfferReply`, `confirm(text, options: tuple[str,...] = ()) -> Confirm`. Each makes exactly one `llm.complete(system, user, max_tokens=300)` call; `system` contains the JSON schema, the enum values, and for departments 2-3 example complaints each (e.g. Neurology: headaches, migraine, dizziness, numbness; Orthopedics: knee/back/joint pain, sprains; ENT: sinus, ear, throat; Cardiology: palpitations, blood pressure follow-up; Primary Care: cough, cold, general check-up, anything else). `user` is the patient text (plus the offered slots rendered as `1. Tue Dec 8 8:00 AM Dr. Emily Chen` for `classify_reply`).
  - Department and topic strings are normalized (`strip()`, case-insensitive match to the canonical enum value) before validation.

- [ ] **Step 1: Write failing tests**

```python
def ex(*r): return Extractor(FakeLLM(list(r)))
def test_department_normalized(): assert ex('{"department":" neurology ","non_booking":null}').classify_department("head").department == "Neurology"
def test_department_outside_enum_raises():
    with pytest.raises(ExtractionError): ex('{"department":"Dermatology","non_booking":null}').classify_department("rash")
def test_non_booking(): assert ex('{"department":null,"non_booking":"refill"}').classify_department("refill").non_booking == "refill"
def test_invalid_json_raises():
    with pytest.raises(ExtractionError): ex("sure!").classify_department("x")
def test_name(): assert ex('{"name":"Jane Doe","for_someone_else":false}').extract_name("Jane Doe") == NameReply("Jane Doe", False)
def test_windows_parsed_and_validated():
    r = ex('{"windows":[{"day":"tue","part":"afternoon"},{"day":"thu","part":"afternoon"}],"soonest":false,"doctor_filter":{"name":"Patel"},"ask_doctors":false,"faq_topic":null,"cancel":false}').extract_windows("tue or thu after 3, with Patel")
    assert r.windows == (Window("tue","afternoon"), Window("thu","afternoon")) and r.doctor_filter == DoctorFilter(name="Patel")
def test_bad_part_raises():
    with pytest.raises(ExtractionError): ex('{"windows":[{"day":"tue","part":"night"}],"soonest":false,"doctor_filter":null,"ask_doctors":false,"faq_topic":null,"cancel":false}').extract_windows("x")
def test_bad_faq_topic_raises():
    with pytest.raises(ExtractionError): ex('{"windows":[],"soonest":false,"doctor_filter":null,"ask_doctors":false,"faq_topic":"parking_rates","cancel":false}').extract_windows("x")
def test_classify_reply_pick_and_prompt_lists_offers(agent):
    offered = agent.find_slots("Orthopedics", [Window("tue","morning")], 2); e = ex('{"kind":"pick","index":2,"description":null,"windows":[],"doctor_filter":null,"faq_topic":null}')
    assert e.classify_reply("the second one", offered).index == 2 and "1. Tue Dec 8" in e.llm.calls[0][1]
def test_classify_reply_bad_kind_raises(agent):
    with pytest.raises(ExtractionError): ex('{"kind":"book_it","index":null,"description":null,"windows":[],"doctor_filter":null,"faq_topic":null}').classify_reply("x", [])
def test_confirm_with_option(): assert ex('{"answer":"no","option":"ENT"}').confirm("no, ENT please", DEPARTMENTS) == Confirm("no","ENT")
def test_confirm_bad_option_raises():
    with pytest.raises(ExtractionError): ex('{"answer":"no","option":"Dermatology"}').confirm("x", DEPARTMENTS)
```

(`agent` fixture: move it from `tests/test_booking_agent.py` into `tests/conftest.py`.)

- [ ] **Step 2: Run `pytest tests/test_extractor.py -v`** — Expected: FAIL, module not found.

- [ ] **Step 3: Implement `booking/extractor.py`** with a private `_ask(system, user) -> dict` (one `complete` call, `json.loads`, strip code fences, raise `ExtractionError`) and one method per shape. Keep `self.llm` public for tests.

- [ ] **Step 4: Run `pytest tests/test_extractor.py -v`** — Expected: 12 PASS.

- [ ] **Step 5: Commit** `feat: schema-validated extractor`

---

### Task 7: Phraser (`phraser.py`)

**Files:**
- Create: `booking/phraser.py`
- Test: `tests/test_phraser.py`

**Interfaces:**
- Consumes: `LLM` (Task 5), `OfferedSlot`, `Doctor` (Task 4).
- Produces: `format_slot(slot: OfferedSlot) -> str` = `"Tue Dec 8, 8:00 AM with Dr. Emily Chen"`; `format_doctor(d: Doctor) -> str` = `"Dr. Maria Lopez, MD, speaks English and Spanish, focus: migraine, concussion"`; `Phraser(llm).phrase(kind: str, data: dict) -> str` (one `complete` call, `max_tokens=150`, system prompt: hospital scheduling assistant on a phone call, say exactly the facts given, one or two sentences, end with the question if `data["question"]` is set, never add slots, doctors or times); `EchoPhraser().phrase(kind, data) -> f"[{kind}] {json.dumps(data, default=str)}"` for tests.

- [ ] **Step 1: Write failing tests**

```python
def test_format_slot_and_doctor(agent):
    s = agent.find_slots("Orthopedics", [Window("tue","morning")], 1)[0]
    assert format_slot(s) == "Tue Dec 8, 8:00 AM with Dr. Emily Chen"
    assert format_doctor(agent.list_doctors("Neurology")[0]).startswith("Dr. Maria Lopez, MD, speaks English and Spanish")
def test_phrase_passes_facts_and_returns_text():
    llm = FakeLLM(["I have Tuesday at 8."]); out = Phraser(llm).phrase("offer", {"slots": ["Tue Dec 8, 8:00 AM with Dr. Emily Chen"], "question": "Any of those?"})
    assert out == "I have Tuesday at 8." and "Dr. Emily Chen" in llm.calls[0][1]
def test_echo_phraser(): assert EchoPhraser().phrase("x", {"a": 1}) == '[x] {"a": 1}'
```

- [ ] **Step 2: Run `pytest tests/test_phraser.py -v`** — Expected: FAIL.
- [ ] **Step 3: Implement `booking/phraser.py`.**
- [ ] **Step 4: Run `pytest tests/test_phraser.py -v`** — Expected: 3 PASS.
- [ ] **Step 5: Commit** `feat: phraser`

---

### Task 8: Conversation, part 1: intake states and scripts

**Files:**
- Create: `booking/conversation.py`
- Test: `tests/test_conversation_intake.py`, `tests/conftest.py` (add `FakeExtractor`, `make_conv`)

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `State(str, Enum)`: `TRIAGE, CONFIRM_DEPT, COLLECT_NAME, COLLECT_TIMES, OFFER, CONFIRM_SLOT, BOOKED, DEFERRED, ESCALATED`
  - `MSG_ESCALATED`, `MSG_DEFER_NON_BOOKING`, `MSG_DEFER_CALLBACK`, `MSG_CLOSED = "This call has ended."` (first three verbatim from Global Constraints)
  - `Turn(state: State, kind: str, data: dict, text: str)`
  - `Conversation(extractor, phraser, agent: BookingAgent, faq: FAQ, trace: Trace, session_id: str, max_turns=12, tradeoff_days=2, offer_n=3)` with `greeting() -> Turn` (kind `ask_complaint`) and `handle(text: str) -> Turn`.
  - Turn kinds produced in this task: `ask_complaint`, `confirm_dept` (data `department`), `list_departments` (data `departments`), `ask_name`, `ask_times`, `reask` (data `question`), `escalated`, `deferred` (data `reason` in `non_booking | callback | cancel`), `closed`.
  - Fixed scripts bypass the phraser; every other kind goes through `phraser.phrase(kind, data)`.
  - Every `handle` emits trace events `turn` (`state_before`, `state_after`, `kind`) and, around each extractor or agent call, `tool_call` (`tool`, `latency_ms`, `ok`).
  - Test helpers in `conftest.py`: `FakeExtractor(script: list)` whose five methods each pop the next scripted object (a dataclass from Task 6) and record `(method, text)` in `.calls`; `make_conv(data_dir, script, trace=None) -> Conversation` using `EchoPhraser`, a real `BookingAgent` on `data_dir`, `FAQ`, `Trace()`.

- [ ] **Step 1: Write failing tests**

```python
def test_greeting(data_dir): assert make_conv(data_dir, []).greeting().kind == "ask_complaint"
def test_red_flag_escalates_before_extractor(data_dir):
    c = make_conv(data_dir, []); t = c.handle("I have chest pain")
    assert t.state == State.ESCALATED and t.text == MSG_ESCALATED and c.extractor.calls == []
    assert not any(e["event"] == "tool_call" and e["tool"].startswith("extract") for e in c.trace.events)
def test_complaint_proposes_department(data_dir):
    t = make_conv(data_dir, [Complaint("Orthopedics", None)]).handle("my knee hurts"); assert (t.state, t.kind, t.data["department"]) == (State.CONFIRM_DEPT, "confirm_dept", "Orthopedics")
def test_non_booking_defers(data_dir):
    t = make_conv(data_dir, [Complaint(None, "refill")]).handle("I need a refill"); assert t.state == State.DEFERRED and t.text == MSG_DEFER_NON_BOOKING
def test_confirm_yes_asks_name(data_dir):
    c = make_conv(data_dir, [Complaint("Orthopedics", None), Confirm("yes", None)]); c.handle("knee"); t = c.handle("yes"); assert (t.state, t.kind) == (State.COLLECT_NAME, "ask_name")
def test_confirm_no_lists_then_pick(data_dir):
    c = make_conv(data_dir, [Complaint("Neurology", None), Confirm("no", None), Confirm("no", "ENT")]); c.handle("head"); t1 = c.handle("no"); t2 = c.handle("ENT please")
    assert t1.kind == "list_departments" and t2.state == State.COLLECT_NAME and c.department == "ENT"
def test_confirm_no_twice_defers(data_dir):
    c = make_conv(data_dir, [Complaint("Neurology", None), Confirm("no", None), Confirm("no", None)]); c.handle("x"); c.handle("no"); assert c.handle("no").text == MSG_DEFER_CALLBACK
def test_confirm_unclear_twice_defers(data_dir):
    c = make_conv(data_dir, [Complaint("Neurology", None), Confirm("unclear", None), Confirm("unclear", None)]); c.handle("x"); assert c.handle("eh").state == State.CONFIRM_DEPT and c.handle("hm").state == State.DEFERRED
def test_name_then_times(data_dir):
    c = make_conv(data_dir, [Complaint("ENT", None), Confirm("yes", None), NameReply("Jane Doe", False)]); c.handle("sinus"); c.handle("yes"); t = c.handle("Jane Doe")
    assert (t.state, t.kind, c.patient) == (State.COLLECT_TIMES, "ask_times", "Jane Doe")
def test_for_someone_else_defers(data_dir):
    c = make_conv(data_dir, [Complaint("ENT", None), Confirm("yes", None), NameReply(None, True)]); c.handle("x"); c.handle("yes"); assert c.handle("for my kid").text == MSG_DEFER_NON_BOOKING
def test_name_unclear_reask_once_then_defer(data_dir):
    c = make_conv(data_dir, [Complaint("ENT", None), Confirm("yes", None), NameReply(None, False), NameReply(None, False)]); c.handle("x"); c.handle("yes")
    assert c.handle("um").kind == "reask" and c.handle("um").state == State.DEFERRED
def test_cancel_at_confirm_defers_goodbye(data_dir):
    c = make_conv(data_dir, [Complaint("ENT", None), Confirm("cancel", None)]); c.handle("x"); t = c.handle("never mind"); assert t.state == State.DEFERRED and t.data["reason"] == "cancel"
def test_extraction_error_reask_once_then_defer(data_dir):
    c = make_conv(data_dir, [ExtractionError("bad"), ExtractionError("bad")]); assert c.handle("x").kind == "reask" and c.handle("x").text == MSG_DEFER_CALLBACK
def test_terminal_state_is_closed(data_dir):
    c = make_conv(data_dir, [Complaint(None, "billing")]); c.handle("bill"); assert c.handle("hello?").text == MSG_CLOSED
```

(`FakeExtractor` raises a scripted item when it is an exception instance.)

- [ ] **Step 2: Run `pytest tests/test_conversation_intake.py -v`** — Expected: FAIL, module not found.

- [ ] **Step 3: Implement `booking/conversation.py` for TRIAGE, CONFIRM_DEPT, COLLECT_NAME, terminal handling, red-flag check, extraction-failure counter (re-ask once, then `MSG_DEFER_CALLBACK`), `dept_no_count` / `unclear_count` per spec §3.2, trace emission.** Leave `COLLECT_TIMES`, `OFFER`, `CONFIRM_SLOT` as `NotImplementedError` for now.

- [ ] **Step 4: Run `pytest tests/test_conversation_intake.py -v`** — Expected: 14 PASS.

- [ ] **Step 5: Commit** `feat: conversation intake states and fixed scripts`

---

### Task 9: Conversation, part 2: times, offers, negotiation

**Files:**
- Modify: `booking/conversation.py`
- Test: `tests/test_conversation_offers.py`

**Interfaces:**
- Consumes: Task 8; `TimesReply`, `OfferReply` (Task 6); `BookingAgent` (Task 4); `FAQ` (Task 5); `format_slot`, `format_doctor` (Task 7).
- Produces turn kinds: `offer` (data `slots: list[str]`, `widened: bool`), `trade_off` (data `preferred`, `soonest`, both formatted), `doctors` (data `doctors: list[str]`, `note` in `None | "other_department" | "no_match"`), `faq` (data `answer`), `confirm_slot` (data `slot`), `reoffer` (same data as `offer`, used after unclear/faq/no-more).
- Session fields on `Conversation`: `department`, `patient`, `windows: list[Window]`, `doctor_filter`, `offered: list[OfferedSlot]`, `rejected: set[str]`, `turns_since_confirm: int`.
- Helper in `conftest.py`: `at_times(data_dir, dept, script) -> Conversation` that drives a fresh conversation to `COLLECT_TIMES` for `dept` with patient `"Jane Doe"`, then appends `script`.

- [ ] **Step 1: Write failing tests**

```python
TR = lambda **k: TimesReply(**{"windows": (), "soonest": False, "doctor_filter": None, "ask_doctors": False, "faq_topic": None, "cancel": False, **k})
OR = lambda kind, **k: OfferReply(**{"kind": kind, "index": None, "description": None, "windows": (), "doctor_filter": None, "faq_topic": None, **k})
def test_windows_offer_three(data_dir):
    t = at_times(data_dir, "Orthopedics", [TR(windows=(Window("tue","morning"),))]).handle("tue morning")
    assert t.state == State.OFFER and t.kind == "offer" and len(t.data["slots"]) == 3 and t.data["slots"][0] == "Tue Dec 8, 8:00 AM with Dr. Emily Chen"
def test_empty_window_widens(data_dir):
    t = at_times(data_dir, "Neurology", [TR(windows=(Window("sat","any"),))]).handle("saturday"); assert t.data["widened"] is True and len(t.data["slots"]) == 3
def test_soonest(data_dir):
    t = at_times(data_dir, "Neurology", [TR(soonest=True)]).handle("first available"); assert t.data["slots"][0].startswith("Mon Dec 7, 8:00 AM")
def test_pick_index_confirms(data_dir):
    c = at_times(data_dir, "Orthopedics", [TR(windows=(Window("tue","morning"),)), OR("pick", index=2)]); c.handle("x"); t = c.handle("the second")
    assert t.state == State.CONFIRM_SLOT and t.data["slot"] == "Tue Dec 8, 8:15 AM with Dr. Emily Chen"
def test_pick_description_by_doctor(data_dir):
    c = at_times(data_dir, "Neurology", [TR(soonest=True), OR("pick", description="the one with Dr. Patel")]); c.handle("x"); assert c.handle("Patel").state == State.CONFIRM_SLOT
def test_pick_out_of_range_is_unclear(data_dir):
    c = at_times(data_dir, "Neurology", [TR(soonest=True), OR("pick", index=7)]); c.handle("x"); t = c.handle("seventh"); assert t.state == State.OFFER and t.kind == "reoffer"
def test_pick_description_no_match_is_unclear(data_dir):
    c = at_times(data_dir, "Neurology", [TR(soonest=True), OR("pick", description="the Friday one")]); c.handle("x"); assert c.handle("friday").kind == "reoffer"
def test_reject_all_asks_times(data_dir):
    c = at_times(data_dir, "Neurology", [TR(soonest=True), OR("reject_all")]); c.handle("x"); assert c.handle("none").state == State.COLLECT_TIMES
def test_more_paginates(data_dir):
    c = at_times(data_dir, "Neurology", [TR(soonest=True), OR("more")]); first = c.handle("x").data["slots"]; nxt = c.handle("later?").data["slots"]
    assert nxt[0] not in first and len(nxt) == 3
def test_more_exhausted_reoffers(data_dir):
    c = at_times(data_dir, "Cardiology", [TR(windows=(Window("tue","morning"),)), OR("more")] + [OR("more")] * 20); c.handle("x")
    for _ in range(20): t = c.handle("more")
    assert t.kind == "reoffer" and t.state == State.OFFER
def test_new_windows_replace(data_dir):
    c = at_times(data_dir, "Orthopedics", [TR(windows=(Window("tue","morning"),)), OR("windows", windows=(Window("wed","afternoon"),))]); c.handle("x"); t = c.handle("actually wednesday")
    assert all(s.startswith("Wed") for s in t.data["slots"]) and c.windows == [Window("wed","afternoon")]
def test_doctor_filter_other_department(data_dir):
    t = at_times(data_dir, "Orthopedics", [TR(doctor_filter=DoctorFilter(name="Haddad"))]).handle("Dr Haddad")
    assert t.kind == "doctors" and t.data["note"] == "other_department" and all(("Chen" in d) or ("Lee" in d) for d in t.data["doctors"])
def test_doctor_filter_no_match_reads_closest(data_dir):
    t = at_times(data_dir, "Neurology", [TR(doctor_filter=DoctorFilter(language="Mandarin"))]).handle("mandarin"); assert t.kind == "doctors" and t.data["note"] == "no_match" and len(t.data["doctors"]) == 2
def test_tradeoff_when_preferred_slower(data_dir):
    t = at_times(data_dir, "Neurology", [TR(doctor_filter=DoctorFilter(gender="F"))]).handle("female doctor")
    assert t.kind == "trade_off" and t.data["preferred"].startswith("Fri Dec 11") and t.data["soonest"].startswith("Mon Dec 7") and t.state == State.OFFER
def test_tradeoff_pick_preferred_keeps_doctor(data_dir):
    c = at_times(data_dir, "Neurology", [TR(doctor_filter=DoctorFilter(gender="F")), OR("pick", description="I'll wait for Dr. Lopez")]); c.handle("x"); assert "Lopez" in c.handle("wait").data["slot"]
def test_soonest_drops_filter_only_explicitly(data_dir):
    c = at_times(data_dir, "Neurology", [TR(doctor_filter=DoctorFilter(gender="F")), OR("soonest")]); c.handle("x"); t = c.handle("whoever is soonest")
    assert c.doctor_filter is None and t.data["slots"][0].startswith("Mon Dec 7")
def test_no_tradeoff_when_within_two_days(data_dir):
    t = at_times(data_dir, "Orthopedics", [TR(doctor_filter=DoctorFilter(name="Lee"))]).handle("Dr Lee"); assert t.kind == "offer"   # Lee Mon 13:00 vs Chen Mon 08:00
def test_ask_doctors_reads_facts(data_dir):
    t = at_times(data_dir, "Neurology", [TR(ask_doctors=True)]).handle("who do you have"); assert t.kind == "doctors" and t.data["note"] is None and t.state == State.COLLECT_TIMES
def test_faq_keeps_state_and_offers(data_dir):
    c = at_times(data_dir, "Neurology", [TR(soonest=True), OR("ask_faq", faq_topic="visit_length"), OR("ask_faq", faq_topic="cancel_policy")]); first = c.handle("x").data["slots"]
    t1 = c.handle("how long"); t2 = c.handle("fee?")
    assert t1.kind == "faq" and t1.data["answer"] == "Appointments are 30 minutes." and t2.state == State.OFFER and c.offered and [format_slot(s) for s in c.offered] == first
def test_faq_urgency_reoffers_soonest(data_dir):
    c = at_times(data_dir, "Neurology", [TR(windows=(Window("fri","any"),)), OR("ask_faq", faq_topic="urgency")]); c.handle("x"); t = c.handle("getting worse")
    assert "911" in t.data["answer"] and t.data["slots"][0].startswith("Mon Dec 7")
def test_red_flag_mid_offer_escalates(data_dir):
    c = at_times(data_dir, "Neurology", [TR(soonest=True)]); c.handle("x"); assert c.handle("what if I get chest pain").state == State.ESCALATED
```

- [ ] **Step 2: Run `pytest tests/test_conversation_offers.py -v`** — Expected: FAIL with `NotImplementedError`.

- [ ] **Step 3: Implement `COLLECT_TIMES` and `OFFER` in `conversation.py`** per spec §3.2 rules. Pin: `_offer()` queries `agent.find_slots(department, windows, offer_n, doctor_filter, after)` excluding `rejected`; empty with non-empty windows -> query again with `windows=[]`, `widened=True`; if `doctor_filter` set and `(offered[0].start - agent.soonest(department).start) > timedelta(days=tradeoff_days)` -> `trade_off` with `offered = [offered[0], soonest_all]`. Pick by description: match a doctor's last name or a formatted slot substring (case-insensitive) against `offered`; 0 or >1 matches -> unclear. `more`: `after = offered[-1].start`; empty result -> `reoffer` same set. FAQ: `faq.render(topic, soonest=format_slot(agent.soonest(...)), dept=department, address="100 Hospital Way")`; for `urgency`/`waitlist`/`np_pa` set `offered` to soonest (for `np_pa` with `DoctorFilter(role="NP")` if any NP in the department) and include `slots` in data; otherwise re-include current `slots`.

- [ ] **Step 4: Run `pytest tests/test_conversation_offers.py -v`** — Expected: 22 PASS.

- [ ] **Step 5: Commit** `feat: slot negotiation`

---

### Task 10: Conversation, part 3: confirm, book, failures, budget

**Files:**
- Modify: `booking/conversation.py`
- Test: `tests/test_conversation_booking.py`

**Interfaces:**
- Consumes: Task 9; `BookResult`, `ToolTimeout` (Task 4); `Confirm` (Task 6).
- Produces turn kinds: `booked` (data `slot`, `appt_id`), `slot_taken` (data `slots`), plus `MSG_DEFER_CALLBACK` after booking failures or turn budget. Idempotency key `f"{session_id}:{slot_id}"`.
- Helper in `conftest.py`: `at_confirm(data_dir, script) -> Conversation` driving Neurology -> soonest -> pick index 1 -> `CONFIRM_SLOT`, then appending `script`.

- [ ] **Step 1: Write failing tests**

```python
def test_yes_books_and_writes_row(data_dir):
    c = at_confirm(data_dir, [Confirm("yes", None)]); t = c.handle("yes")
    assert t.state == State.BOOKED and t.kind == "booked" and t.data["appt_id"] == "A0002"
    rows = load_appointments(data_dir/"appointments.csv"); assert len(rows) == 2 and rows[-1].patient == "Jane Doe" and rows[-1].key == f"{c.session_id}:{rows[-1].doctor_id}:{rows[-1].start.isoformat()}"
def test_no_removes_slot_and_reoffers(data_dir):
    c = at_confirm(data_dir, [Confirm("no", None)]); gone = format_slot(c.offered[0]); t = c.handle("no")
    assert t.state == State.OFFER and gone not in t.data["slots"] and c.offered[0].slot_id in c.rejected
def test_unclear_never_books(data_dir):
    c = at_confirm(data_dir, [Confirm("unclear", None)] * 3)
    for _ in range(3): t = c.handle("hmm")
    assert t.state == State.CONFIRM_SLOT and len(load_appointments(data_dir/"appointments.csv")) == 1
def test_rejected_slot_never_offered_again(data_dir):
    c = at_confirm(data_dir, [Confirm("no", None), OR("reject_all"), TR(soonest=True)]); gone = c.offered[0].slot_id; c.handle("no"); c.handle("none"); t = c.handle("anything")
    assert gone not in [s.slot_id for s in c.offered]
def test_slot_taken_reoffers(data_dir):
    c = at_confirm(data_dir, [Confirm("yes", None)]); other = BookingAgent(data_dir/"doctors.csv", data_dir/"schedule.csv", data_dir/"appointments.csv")
    other.book(c.offered[0].slot_id, "other", "Sam"); t = c.handle("yes")
    assert t.kind == "slot_taken" and t.state == State.OFFER and len(load_appointments(data_dir/"appointments.csv")) == 2
def test_book_timeout_retries_same_key_then_succeeds(data_dir, monkeypatch):
    c = at_confirm(data_dir, [Confirm("yes", None)]); real = c.agent.book; keys = []
    def flaky(slot_id, key, patient):
        keys.append(key); 
        if len(keys) < 3: raise ToolTimeout()
        return real(slot_id, key, patient)
    monkeypatch.setattr(c.agent, "book", flaky); t = c.handle("yes")
    assert t.state == State.BOOKED and len(set(keys)) == 1 and len(keys) == 3
def test_book_timeout_three_times_defers(data_dir, monkeypatch):
    c = at_confirm(data_dir, [Confirm("yes", None)]); monkeypatch.setattr(c.agent, "book", lambda *a: (_ for _ in ()).throw(ToolTimeout()))
    assert c.handle("yes").text == MSG_DEFER_CALLBACK
def test_turn_budget_defers(data_dir):
    c = at_times(data_dir, "Neurology", [TR(soonest=True)] + [OR("ask_faq", faq_topic="visit_length")] * 12); c.handle("x")
    for _ in range(10): t = c.handle("how long"); 
    assert t.state == State.OFFER
    assert c.handle("how long").text == MSG_DEFER_CALLBACK   # 13th patient turn after CONFIRM_DEPT (name + times + 10 faq = 12 allowed; the next defers)
def test_booked_then_closed(data_dir):
    c = at_confirm(data_dir, [Confirm("yes", None)]); c.handle("yes"); assert c.handle("yes").text == MSG_CLOSED and len(load_appointments(data_dir/"appointments.csv")) == 2
def test_trace_records_tool_calls(data_dir):
    c = at_confirm(data_dir, [Confirm("yes", None)]); c.handle("yes"); tools = [e["tool"] for e in c.trace.events if e["event"] == "tool_call"]
    assert "book" in tools and "find_slots" in tools and all(e["ok"] for e in c.trace.events if e["event"] == "tool_call")
```

- [ ] **Step 2: Run `pytest tests/test_conversation_booking.py -v`** — Expected: FAIL with `NotImplementedError`.

- [ ] **Step 3: Implement `CONFIRM_SLOT`, `_book()` (up to 3 attempts on `ToolTimeout`, same key; `slot_taken` -> remove from `offered`, re-query, kind `slot_taken`; `unknown_slot` -> trace `error`, `MSG_DEFER_CALLBACK`), turn-budget counter (`turns_since_confirm` increments on every patient turn after `CONFIRM_DEPT` was passed; when it exceeds `max_turns` (i.e. the 13th turn) without BOOKED -> `MSG_DEFER_CALLBACK`), and BOOKED terminal.**

- [ ] **Step 4: Run `pytest -q`** — Expected: all tests PASS (about 85).

- [ ] **Step 5: Commit** `feat: confirmation, booking, failure handling, turn budget`

---

### Task 11: CLI, README, demo

**Files:**
- Create: `booking/cli.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `Conversation`, `Extractor(OpenRouterLLM())`, `Phraser(OpenRouterLLM())`, `BookingAgent`, `FAQ`, `Trace`.
- Produces: `python -m booking.cli [--trace traces/<session>.jsonl]` prints `agent: <greeting>`, reads `patient: ` lines, prints `agent: <text>`, exits when the state is terminal. Exits with a clear message if `OPENROUTER_API_KEY` is unset.

- [ ] **Step 1: Implement `booking/cli.py`** (`main()` with `argparse`; `session_id = uuid4().hex[:8]`; data paths relative to repo root).

- [ ] **Step 2: Run the spec's verification scripts 2-8 by hand** (`python -m booking.cli`), checking each expected outcome:
  - Script 2: knee -> Orthopedics -> yes -> name -> "Tuesday morning" -> 3 offers -> "the second one" -> read-back -> "yes" -> confirmation; new row in `data/appointments.csv`.
  - Script 3: "What's your first available?" -> "Saturdays?" (honest no, widened) -> "Tuesday or Thursday after 3" -> "none of those" -> "Wednesday works" -> "the first" -> "yes".
  - Script 4: "Do you have a female doctor who speaks Spanish?" in Neurology -> trade-off stated -> "I'll wait for her" -> booked with Dr. Lopez. Re-run answering "whoever is soonest" -> Dr. Patel.
  - Script 5: mid-offer "how long is the visit?" and "is there a cancel fee?" -> FAQ answers, same offers.
  - Script 6: two terminals pick the same slot -> second gets `slot_taken`; one row.
  - Script 7: "chest pain" -> 911 line; trace has no `extract*` tool call.
  - Script 8: "I need a refill" -> another-team script.
  Note any extractor misreads (wrong `kind`, wrong window) and adjust the extractor prompt examples; re-run `pytest -q` after any change.

- [ ] **Step 3: Write `README.md`**: what it is, the assumptions, `pip install -r requirements.txt`, `export OPENROUTER_API_KEY=...` and optional `BOOKING_MODEL`, `pytest -q`, `python -m booking.cli`, the 7 demo scripts, where traces go, known limitations (keyword-only guard, one booking per call, no cancel/reschedule).

- [ ] **Step 4: Reset demo data** (`git checkout data/appointments.csv`) so the repo keeps only the seed row.

- [ ] **Step 5: Commit** `feat: cli and readme`

---

### Task 12 (stretch): Browser voice

Only if Tasks 1-11 are done inside the 3 hours. Create `voice/stt.py` (`transcribe(audio: bytes) -> str`), `voice/tts.py` (`speak(text: str) -> bytes`), `voice/server.py` (FastAPI `POST /turn` taking `session_id` and either `text` or an audio upload, returning `{text, audio_b64, state}`; sessions in a dict), `voice/static/index.html` (mic button via `MediaRecorder`, transcript list, `<audio>` playback). Vendor for STT/TTS chosen at the time; keys via env vars. No tests beyond a `POST /turn` text round-trip with `FakeExtractor`.

---

## Self-review notes

- Spec coverage: F1 Tasks 6+8; F2 Tasks 4+9; F3 Task 9; F4 Tasks 4+9; F5 Task 9; F6 Tasks 5+9; F7 Tasks 4+10; F8 Tasks 5+8+9; F9 Task 8; F10 Tasks 5+8+10. Scripts verbatim in Task 8. Verification 1-8 in Tasks 10-11. Monitoring metrics (§4) are derivable from the trace events emitted in Tasks 8-10; no extra task.
- Type consistency: `Window`, `DoctorFilter`, `OfferedSlot`, `BookResult` defined once in Task 4 and consumed by name in 6, 7, 9, 10; `Turn.kind` strings listed in each producing task and asserted by the same strings in tests.
- Review Focus items each have a named test: 1 `test_department_normalized`, 2 `test_pick_out_of_range_is_unclear`, 3 `test_more_exhausted_reoffers`, 4 `test_book_unknown_slot_never_raises`, 5 `test_red_flag_mid_offer_escalates`.
