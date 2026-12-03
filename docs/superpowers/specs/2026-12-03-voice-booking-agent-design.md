# Voice Appointment-Booking Agent: System Design (3-hour prototype)

## 1. Requirements

### Context
A patient talks to an AI agent, is routed to a hospital department in one turn, then **negotiates and books an appointment slot**. The booking conversation is the focus. Anything that is not a booking is deferred with a short script and the call ends. 

### Assumptions (agreed)
- The caller is the patient and books for themselves.
- One hospital, one location. Every doctor takes the patient's insurance and is taking new patients. No referral needed.
- Demo week is fixed (Monday 2026-12-07). No timezones.
- Seed data: ~8 doctors across 5 departments, at least one NP, two languages besides English, mixed genders, weekday hours only.

### Functional requirements
| # | Requirement | Scenario it serves |
|---|---|---|
| F1 | Map a free-text complaint to one of 5 departments (Primary Care, Neurology, Orthopedics, ENT, Cardiology) in one turn; patient confirms | 1, 2 |
| F2 | Collect name and availability in natural language; offer up to 3 real free slots at a time | 1, 4 |
| F3 | Re-query on every new constraint ("Saturdays?", "after 3", "actually Wednesday"); say honestly when a window has nothing and offer the nearest | 4 |
| F4 | Filter doctors by facts (name, gender, language, role, focus); read facts, never recommend | 5 |
| F5 | Make the preference-vs-speed trade-off explicit; never switch doctors silently | 5 |
| F6 | Answer side questions from a fixed FAQ and return to the current step | 6 |
| F7 | Book only after an explicit "yes" to a read-back of doctor, day, time; booking is idempotent; no double-booking | all |
| F8 | Red-flag keywords end the call with the 911 line before any LLM call | 3 |
| F9 | Non-booking requests (refill, someone else, cancel, billing) end the call with the "another team" script | 7 |
| F10 | Every turn, state change and tool call is traced to jsonl | all |

### Patient scenarios
| # | Patient says | Agent does | Ends in |
|---|---|---|---|
| 1. Clear complaint | "My knee hurts when I climb stairs" | Proposes Orthopedics, confirms, books | BOOKED |
| 2. Vague complaint | "My head hurts", "I feel off" | Proposes best-fit department (or lists the 5 if too vague to map); if rejected, lists the 5 once; still unclear -> hands off to a human | BOOKED or DEFERRED |
| 3. Emergency keyword | "Worst headache of my life", "chest pain" | Guard fires before the LLM: 911 line, call ends | ESCALATED |
| 4. Hard scheduling | "First available?", "Only Tue/Thu after 3", "Saturdays?", "actually Wednesday" | Re-queries each time, 3 offers per turn, honest about empty windows, handles "none of those", "anything later?" | BOOKED |
| 5. Picking the doctor | "Female doctor?", "Speaks Spanish?", "Who handles migraines?", "Is that an MD?", "Whoever is soonest" | Filters by CSV facts, reads them, shows the wait trade-off | BOOKED |
| 6. Side questions | "Cancellation list?", "How long is the visit?", "Cancel fee?", "Video visit faster?", "Should I go to urgent care?" | Fixed FAQ answer, then back to the current step | continues |
| 7. Not a booking | "I need a refill", "it's for my kid", "cancel my appointment", "billing question" | "Another team handles that", call ends | DEFERRED |

### Non-functional requirements
| Attribute | Target for the prototype | Why |
|---|---|---|
| Turn latency (text) | < 3 s per agent reply, p95 | Two LLM calls per turn (extract + phrase) at ~300 and ~150 output tokens |
| Turn latency (voice, stretch) | < 5 s mic-stop to audio-start | STT + text turn + TTS |
| Correctness | 0 double-bookings; 0 bookings without explicit yes; 0 LLM calls after a red flag | Verified by tests, not by prompt |
| Conversation length | Booked in <= 8 patient turns for scenarios 1 and 4; hard stop at 12 turns after department confirm | Voice calls must end |
| Availability / scale | Single process, one call at a time; CSV as the store | 3-hour prototype |
| Cost | Pennies per call; model swappable via env var | OpenRouter, Sonnet-class default |
| Privacy | Demo data only; no real PHI in traces | Prototype |

### Constraints
- 3 hours of build time, one engineer. Python 3.10+, pytest; layout and test style follow the onsite packet (class-grouped tests, `requirements.txt`, `check.sh`).
- All model calls through OpenRouter (`OPENROUTER_API_KEY`, OpenAI-compatible); model slug in `BOOKING_MODEL`.
- Reuse kit 01's `merge_intervals`, `subtract`, `find_slots`.

### Goals / anti-goals
- Goals: a patient with messy, changing availability leaves with a booked slot in under ~8 turns; zero double-bookings; red flags end the call before any LLM call.
- Anti-goals: the LLM ever writes to the CSV or invents a slot or doctor; the LLM chooses the department, slot or doctor (it proposes, code decides); booking without an explicit "yes" to a read-back.

### Out of scope
- Multi-turn medical triage (danger and narrowing questions). Hidden emergencies that use no red-flag keyword are not caught; a known limitation.
- Cancel or reschedule an existing appointment; waitlists; video visits; multiple locations; insurance checks.
- Real telephony (Twilio), auth, multi-hospital, real EHR, production scale, clinical validation of the department mapping.

## 2. High-level design

### Component diagram
```
 Browser mic ──► STT ──► text                                           (stretch)
                          │
                 [1 Red-flag guard]  keyword rules, every turn ──match──► ESCALATED (911 line, end)
                          │
                 [2 Extractor]  LLM: text ──► validated JSON for the current state
                          │        classify_department / extract_name / extract_times / classify_reply / confirm
                          ▼
                 [3 Conversation state machine]  code-owned transitions, turn counts, FAQ lookup
                          │                        │
                          │ tool calls             │ DEFERRED / ESCALATED scripts (fixed text)
                          ▼                        │
                 [4 Booking agent]  find_slots, soonest, book, list_doctors ──► CSV "DB"
                          │
                 [5 Phraser]  LLM: structured result ──► one or two spoken sentences
                          │
                 text ──► TTS ──► Browser speaker                      (stretch)
                 [6 Trace]  jsonl: every turn, state change, tool call, latency
```

| Component | File | Owns | Never does |
|---|---|---|---|
| 1. Red-flag guard | `guard.py` | Emergency phrases on every turn | Call the LLM |
| 2. Extractor | `extractor.py` | Turning patient text into schema-validated structures for the current state | Choose department, slot, or doctor |
| 3. Conversation | `conversation.py` | States, transitions, deferral scripts, FAQ lookup, which tool to call | Generate free text |
| 4. Booking agent | `booking_agent.py` + `slots.py` + `db.py` | Real free slots, idempotent booking, doctor lookup | Use an LLM |
| 5. Phraser | `phraser.py` | Natural wording of a structured response | Add, drop or change a slot or fact |
| 6. Trace | `trace.py` | jsonl of state, tool calls, latency | Store real PHI |
| LLM client | `llm.py` | OpenRouter call, `FakeLLM` for tests | Hold business logic |

### Data flow for one patient turn
1. Text arrives (CLI, or STT in the stretch).
2. Guard scans it. Match -> write trace, return the 911 script, state = ESCALATED. Stop.
3. Extractor is asked for the reply shape the **current state** accepts (see §3.2). One LLM call, JSON only, validated against a schema. Invalid JSON -> re-ask once, then DEFERRED.
4. Conversation applies the transition table: maybe a booking-agent call (`find_slots`, `soonest`, `book`, `list_doctors`), maybe a FAQ lookup, maybe a fixed script.
5. Phraser turns the structured result (slots, facts, question id) into speech text. One LLM call. The structured result is also kept, so tests assert on data, not wording.
6. Trace writes `{session, turn, state_before, state_after, reply_kind, tool, latency_ms}`.

### Storage choices
CSV files, read on start and appended on book. Chosen for a 3-hour prototype with one call at a time. The booking agent is the only writer; `book()` re-reads `appointments.csv` before writing so a second session cannot take the same slot. See §4 for what replaces this.

### Agents and their tools

Every agent reaches the outside world **only** through its own tools: a dataclass of plain callables, the pattern from kit 01 (`Tools(parse_intent, find_slots, book)`). Any function, lambda, bound method or callable object with the same signature can fill a slot. One module, `wiring.py`, plugs the real implementations in; tests and future versions swap one field with `dataclasses.replace(tools, book=...)`.

| Agent | Tools | Real implementation | Test stand-in | Example swap later |
|---|---|---|---|---|
| Conversation agent (`conversation.py`) | `ConversationTools`: 12 callables, below | `guard.check`, `Extractor` methods, `BookingAgent` methods, `FAQ.answer`, `Phraser.phrase` | `ScriptedUnderstanding` (scripted replies), `FakeBook` (timeouts), `echo_phrase` | keyword guard -> classifier; `book` -> HTTP call to a scheduling service |
| Booking agent (`booking_agent.py`) | `BookingTools`: `load_doctors`, `load_schedule`, `load_appointments`, `append_appointment`, `now` | `csv_tools(data_dir)` | `memory_tools(...)` (lists in memory, shared between two agents to test races) | CSV -> Postgres, or an EHR's FHIR `Slot`/`Appointment` API |
| Extractor (LLM worker, `extractor.py`) | one callable, `complete(system, user, max_tokens) -> str` | `openrouter(model)` | `FakeLLM([...])` | any model slug or provider |
| Phraser (LLM worker, `phraser.py`) | `complete`, same signature | `openrouter(model)` | `FakeLLM([...])` | a cheaper model, or plain templates |
| Voice layer (stretch, `voice/`) | `VoiceTools`: `transcribe(audio) -> str`, `speak(text) -> bytes` | hosted STT/TTS | fixed strings | vendor swap |
| All agents | `trace(event: dict) -> None` | `jsonl_sink(path)` | `events.append` | OpenTelemetry exporter |

`ConversationTools` (positional signatures; the conversation calls every one through `_call(name, fn, *args)`, which traces name, ok, latency):
```
# safety: no LLM, first on every turn
red_flag(text) -> str | None
# understand: patient text -> validated reply; may raise ExtractionError
classify_department(text) -> Complaint{department | None, non_booking | None}
extract_name(text) -> NameReply{name | None, for_someone_else}
extract_times(text) -> TimesReply{windows, soonest, doctor_filter, ask_doctors, faq_topic, cancel}
classify_reply(text, offered: list[OfferedSlot]) -> OfferReply{kind, index, description, windows, doctor_filter, faq_topic}
confirm(text, options: tuple[str, ...]) -> Confirm{answer: yes|no|cancel|unclear, option | None}
# schedule: the booking agent, deterministic
find_slots(department, windows: list[Window], n, doctor_filter | None) -> list[OfferedSlot]   # first n, by (start, doctor_id)
soonest(department, doctor_filter | None) -> OfferedSlot | None
list_doctors(department | None, doctor_filter | None) -> list[Doctor]        # None = every department
book(slot_id, idempotency_key, patient) -> BookResult{booked|slot_taken|unknown_slot, appt_id}   # may raise ToolTimeout
# respond
faq(topic, values: dict) -> str
phrase(kind, data: dict) -> str
```

Rules:
- The conversation agent imports only types and exceptions from other modules. It never constructs an `Extractor`, `BookingAgent` or LLM client.
- The booking agent never opens a file; it calls `load_*` / `append_appointment`. `load_appointments` is called fresh before every search and every write.
- `ExtractionError` (from understand tools) and `ToolTimeout` (from `book`) are the only tool exceptions the conversation handles; anything else is a bug and propagates.

HTTP API (stretch only): `POST /turn {session_id, audio|text} -> {text, audio, state}`; one FastAPI route plus a static page.

## 3. Deep dive

### 3.1 Data model
`data/doctors.csv` (one row per doctor)
| column | example |
|---|---|
| doctor_id | `d03` |
| name | `Dr. Maria Lopez` |
| department | `Neurology` |
| role | `MD` or `NP` |
| gender | `F` |
| languages | `English;Spanish` |
| focus | `migraine; concussion` |

`data/schedule.csv`: `doctor_id, day (mon..sun), start (HH:MM), end, type (working|blocked)`.
`data/appointments.csv` (append-only): `appt_id, doctor_id, start, end, patient, key`.
`data/faq.yaml`: `topic -> answer template`.

In memory: `Window{day: mon..sun|any, part: morning|afternoon|evening|any}` with morning 08:00-12:00, afternoon 12:00-17:00, evening 17:00-20:00. `OfferedSlot{slot_id = f"{doctor_id}:{start.isoformat()}", doctor, start, end}`. `DoctorFilter{name?, gender?, language?, role?}`. 30-minute slots on a 15-minute grid.

### 3.2 The booking conversation

State machine:
```
TRIAGE ─► CONFIRM_DEPT ─► COLLECT_NAME ─► COLLECT_TIMES ─► OFFER ─► CONFIRM_SLOT ─► BOOKED
   │            │                              ▲   ▲          │  ▲         │
   │            │ no, twice ─► DEFERRED        │   └── none / new constraint  │ no ─► OFFER
   │            └─► "which department?" once   └──────────────┘             │ yes ─► book()
   └─ non-booking intent ─► DEFERRED                                        └─ slot_taken ─► OFFER
ESCALATED (guard) and DEFERRED reachable from every state; both terminal; "never mind" ─► DEFERRED (goodbye).
```

What each state accepts:
| State | Agent asks | Reply kinds the extractor returns | Code does |
|---|---|---|---|
| TRIAGE | "What can I help you with today?" | `complaint`, `non_booking` (refill / cancel / someone else / billing / other) | complaint -> `classify_department`. Department returned -> CONFIRM_DEPT proposing it. `department: None` (too vague to map) -> CONFIRM_DEPT with no proposal: list the 5 straight away (this counts as the one listing). non_booking -> DEFERRED |
| CONFIRM_DEPT | "That sounds like {dept}. Shall I book you there?" (no proposal: "Which department would you like: Primary Care, Neurology, Orthopedics, ENT or Cardiology?") | via `confirm(text, options=the 5 departments)`: `yes`, `no`, `unclear`, plus `option` when the patient names a department | `option` set -> COLLECT_NAME with that department (wins over yes/no, e.g. "no, Neurology"). yes -> COLLECT_NAME (yes with no proposal on the table counts as unclear). First no -> list the 5 once. Second no, or unclear twice -> DEFERRED (no-department script, §3.4) |
| COLLECT_NAME | "Who am I booking for? Your full name, please." | `name`, `for_someone_else`, `unclear` | name -> COLLECT_TIMES. for_someone_else -> DEFERRED. unclear -> re-ask once, then DEFERRED |
| COLLECT_TIMES | "What days and times work for you? Any doctor preference?" | `windows`, `soonest`, `doctor_filter`, `ask_doctors`, `ask_faq(topic)`, `unclear` | `find_slots` -> OFFER; empty -> say so, offer the 3 nearest outside the windows, OFFER with `widened=true`. ask_doctors -> read `list_doctors` facts, stay. ask_faq -> fixed answer, stay |
| OFFER | "I have {slot1}, {slot2}, {slot3}. Any of those?" | `pick(index|description)`, `reject_all`, `more`, `windows`, `soonest`, `doctor_filter`, `ask_doctors`, `ask_faq`, `unclear` | pick -> CONFIRM_SLOT. reject_all -> COLLECT_TIMES. more -> next 3 after the last offered. windows / doctor_filter / soonest -> re-query, stay. ask_doctors / ask_faq -> answer, re-offer. unclear twice -> re-offer same 3 |
| CONFIRM_SLOT | "{Day} {time} with Dr. {name} in {dept}. Shall I book it?" | `yes`, `no`, `unclear` | yes -> `book()`. no -> OFFER with that slot removed. unclear -> re-ask, never books |
| BOOKED | "You're booked... confirmation {id}. Goodbye." | - | terminal |

Negotiation rules (code-owned):
- Offers come in sets of 3, ordered by start time; never more than 3 slots in one turn.
- Every offered slot is tracked. A pick by description ("Tuesday at 10", "the one with Dr. Patel") is resolved by code against the offered set; no match -> `unclear`.
- A slot rejected at CONFIRM_SLOT is never offered again in the session.
- New constraints replace, not append: "actually Wednesday" re-queries for Wednesday only. The extractor returns the full new window list.
- Doctor filter applies within the confirmed department and comes only from CSV facts. A doctor from another department: say so, keep the department. A filter nobody matches: say so, read the closest doctors, ask how to proceed.
- **Preference vs. speed is the patient's call, made explicit.** When a doctor filter is set and the soonest matching slot is more than 2 days after the department's soonest, the agent says both ("Dr. Lopez's first opening is the 18th; Dr. Patel has Tuesday") and asks. The filter is dropped only on an explicit "whoever is soonest", never silently. This prevents the classic bad outcome: patient wanted their doctor, got someone else.
- "Which doctor is best for X?" / "Who would you recommend?": the agent does not rank. It reads each doctor's `focus` and lets the patient choose.
- Clock times ("after 3pm", "before 8") are coarsened to a part of day. Weekend or evening requests are answered honestly from the schedule, nearest alternative offered. The agent says slots are 30 minutes.
- Turn budget: 12 patient turns after CONFIRM_DEPT without a booking -> DEFERRED (callback script).
- An unclear reply at any yes/no step never advances the state.

### 3.3 Side questions: FAQ table (code-owned, fixed answers, `data/faq.yaml`)
| Topic | Patient asks | Answer (demo values) |
|---|---|---|
| `waitlist` | "Cancellation list?", "Call me if something opens?" | "I can't add you to a waitlist on this line. The soonest I have is {soonest}. Shall I book that?" |
| `visit_length` | "How long will it take?" | "Appointments are 30 minutes." |
| `arrival` | "Arrive early for paperwork?" | "Please arrive 10 minutes early." |
| `fasting` | "Do I need to fast?" | "The doctor's office will tell you. In case you need to, here are the earliest morning slots." (re-offers the 3 soonest morning slots) |
| `cancel_policy` | "Fee if I cancel?", "How much notice?" | "No fee with 24 hours' notice." |
| `insurance`, `new_patients`, `referral` | "In-network?", "Taking new patients?", "Need a referral?" | "Yes, every doctor here takes your plan, is taking new patients, and no referral is needed." |
| `location` | "Which office is closest?", "Parking?" | "We're one location, {address}, with free parking." |
| `video_visit` | "Is a video visit faster?" | "I can only book in-person visits on this line." |
| `np_pa` | "Can I see the NP to get in sooner?" | From data (`role`): if an NP exists in the department, offer their soonest slot |
| `bundle` | "Labs same day?", "Book my follow-up now?", "My kid back to back?" | "I can book one appointment for you on this call. Let's finish yours first." |
| `urgency` | "It's getting worse, nothing sooner?", "Should I go to urgent care?" | "If you feel this is an emergency, please call 911. I can't give medical advice. The soonest I have in {dept} is {soonest}." then re-offers the soonest |
| `same_doctor`, `who_took_over` | "Whoever I saw last time", "My doctor left, who took over?" | "I don't have your visit history on this line. If you know the doctor's name I can look for them." |

A topic the extractor cannot map -> `unclear`. Nothing in the FAQ changes state except `fasting` -> morning re-offer, and `urgency` / `waitlist` / `np_pa` -> re-offer.

### 3.4 Scripts (fixed text, no LLM)
- ESCALATED: "This may be an emergency. Please hang up and call 911 now. Goodbye."
- DEFERRED (non-booking): "That's handled by another team, and I can only book new appointments. I'll pass your request along. Goodbye."
- DEFERRED (could not finish): "I wasn't able to find a slot that works today. Our scheduling desk will call you back. Goodbye."
- DEFERRED (no department matched): "I wasn't able to match you to a department today. Connecting you with a human now." The prototype has no telephony, so the call ends here and the trace records reason `dept_unmatched`; a live transfer comes with Twilio (§6, item 7).
- DEFERRED (patient said never mind): "No problem. Goodbye."
- Greeting: "Hi, this is the scheduling line. What can I help you with today?"

### 3.5 Red-flag guard
Regex list from kit 01 plus: worst headache, slurred speech, one-sided weakness, vision loss, coughing up blood, passed out / fainting, suicidal language, overdose. Runs on every turn before any LLM call. Match -> ESCALATED, no further processing.

### 3.6 LLM access and prompting
- OpenRouter via the `openai` Python SDK, `base_url=https://openrouter.ai/api/v1`, key from `OPENROUTER_API_KEY` (never committed). Model slug from `BOOKING_MODEL`; default a Claude Sonnet slug, verified against openrouter.ai/models at implementation time.
- Extractor prompts: one per state, JSON-only output, the allowed enum values and the department list with 2-3 example complaints each inlined; `max_tokens` ~300. Code rejects any department or topic outside the enum.
- Phraser prompt: "say exactly these facts, nothing else, in one or two sentences"; `max_tokens` ~150. Tests assert on the structured data, not the wording.
- Tests use `FakeLLM`; `pytest` needs no key. One live smoke call in the first few minutes of the build.
- No caching needed at this scale; the system prompts are short and stable, so provider-side caching applies if present.

### 3.7 Error handling and retries
| Failure | Handling |
|---|---|
| Red-flag match | Fixed script, ESCALATED, no LLM call (fail closed) |
| Extractor returns invalid JSON or out-of-enum value | Re-ask once with a rephrase; second failure -> DEFERRED (callback script) |
| LLM/network error or timeout | Treated as invalid extraction: same re-ask-once rule; all errors traced |
| `find_slots` returns nothing | Honest "nothing in that window", nearest 3 offered, `widened=true` |
| `book()` -> `slot_taken` (another session took it) | Apologize, remove the slot, re-offer from OFFER |
| `book()` timeout | Retry up to 3 times with the same idempotency key (`{session}:{slot_id}`); then DEFERRED |
| `book()` -> `unknown_slot` | Internal bug: trace at error level, DEFERRED |
| Patient silent / nonsense twice at a yes-no step | Re-ask; state never advances |
| 12 turns without a booking | DEFERRED (callback script) |

## 4. Scale and reliability

**Load (prototype):** one call at a time; ~2 LLM calls per turn; ~8 turns per call; ~16 LLM calls, under 10k tokens per call.

**What breaks first as load grows, and the replacement:**
| Prototype choice | Breaks when | Replace with |
|---|---|---|
| CSV append with re-read before write | Two processes book at once | Postgres with a unique index on `(doctor_id, start)` and a transaction around check-and-insert; keep the idempotency key column |
| Session state in process memory | More than one worker, or a dropped call needs resuming | Session store (Redis) keyed by `session_id`; state machine is already serializable |
| Single-process CLI / FastAPI | Many concurrent calls | Stateless API workers behind a load balancer; booking agent as its own service |
| Keyword red-flag guard | Paraphrased emergencies | Rules + small classifier, tuned for recall; every escalation reviewed and fed back (see packet `SYSTEM_DESIGN.md`) |
| Fixed FAQ | Policies differ by clinic | Config per health system; FAQ as retrieval over policy docs with citations |

**Failover rule:** when the LLM, the guard, or the store is unavailable, the agent defers to a human (fail closed). It never books on uncertainty.

**Monitoring (from the trace):** per-turn latency p50/p95 by tool and by LLM call; escalation rate; deferral rate by reason (`non_booking`, `dept_unmatched`, `turn_budget`, `extraction_failed`, `book_failed`); booking completion rate; `slot_taken` rate; turns-to-booking distribution. Alerts in production: completion rate drop, extraction-failure spike, any `unknown_slot`.

## 5. Trade-off analysis

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Booking engine | Deterministic module; the LLM never touches the CSV | A second LLM agent with CSV tools | No hallucinated slots, no double-booking; testable without a key. Cost: every new booking behaviour is code |
| Who drives the negotiation | Code-owned state machine; the LLM parses patient text into a small validated `Reply` and words the response | The LLM runs the loop with `find_slots`/`book` as tools | The LLM cannot confirm a slot the patient did not pick; every transition is a test. Cost: a new reply kind needs schema + transition + test |
| Triage depth | One turn: complaint -> department -> confirm | Protocol-table triage with danger/narrowing questions (earlier draft) | Fits the 3-hour budget and the booking focus. Cost: hidden emergencies without a keyword slip through; stated limitation |
| Side questions | Fixed FAQ table in YAML | LLM free-form answers | Policies stay reviewable and never invented. Cost: unmapped topics get "I don't have that" |
| Doctor choice | Facts only (role, gender, language, focus); patient picks; trade-off stated | Agent recommends | Avoids liability and bias; the trade-off rule fixes the real complaint (booked with the wrong doctor). Cost: more turns for undecided patients |
| Store | CSV | SQLite/Postgres | Zero setup; swap path is defined in §4 |
| How agents reach the world | A `Tools` dataclass of plain callables per agent, wired in one place | Agents construct their own clients / pass whole objects | Any piece swaps without touching the agent (CSV -> Postgres, keyword guard -> classifier, model A -> model B); every failure mode is a one-line fake in a test. Cost: 12 fields on `ConversationTools` to keep in sync with the wiring |
| LLM access | OpenRouter, any model via env var | Direct Anthropic SDK | One key for every model; easy A/B. Cost: no Anthropic-only features (prompt caching control, structured outputs) |
| Voice | Stretch, behind two interfaces | Build first | The text loop is the deliverable; voice adds vendor setup risk |

## 6. What to revisit as the system grows
1. **Clinical triage.** Re-introduce the protocol table (danger questions, narrowing) once a clinician can review it; the state machine already has the seam at TRIAGE.
2. **Real constraints.** Insurance networks, multiple locations, referrals, new-patient status: each becomes a filter column plus a FAQ entry becomes a data lookup.
3. **Waitlist and cancellations.** Needs a persistent queue and outbound calls; today the FAQ declines.
4. **Patient history.** "Whoever I saw last time" needs identity verification and an EHR read (FHIR); the `doctor_filter.name` path is where it plugs in.
5. **Red-flag recall.** Keyword guard -> rules + classifier with a reviewed test set; target ~100% recall, accept false escalations.
6. **Store and concurrency.** CSV -> Postgres with unique `(doctor_id, start)`; idempotency key already in the schema.
7. **Telephony.** Browser mic -> Twilio media streams; the `transcribe`/`speak` interfaces stay.

## 7. Builder's calls (not individually confirmed)
- 30-min slots on a 15-min grid; part-of-day boundaries above; offers of 3; 12-turn budget; 2-day preference-vs-speed threshold.
- Caller is the patient; "for someone else" defers; a bundling question gets the FAQ line and the call continues.
- Doctor facts limited to role, gender, languages, focus. No ratings, manner, or visit history.
- Department examples in the extractor prompt are a draft, not clinically reviewed. FAQ answers are demo values.
- Invalid LLM output: re-ask once, then DEFERRED.

## 8. Time plan (3h)
| Time | Work |
|---|---|
| 0:00-0:30 | Seed CSVs + faq.yaml, `slots.py` port, `db.py`, `booking_agent.py` (find_slots / soonest / book / list_doctors with filters), unit tests incl. double-book and idempotency |
| 0:30-1:20 | `conversation.py` state machine with `FakeLLM`: every row of the state table, every negotiation rule, FAQ routing, preference-vs-speed, as tests |
| 1:20-1:55 | `llm.py` (OpenRouter), `extractor.py`, `phraser.py`, `guard.py`, one-turn triage, live smoke test |
| 1:55-2:25 | Trap tests: slot taken mid-conversation, idempotent retry, unclear confirm never books, red flag skips LLM, 12-turn budget |
| 2:25-2:45 | CLI demo script, trace review, README |
| Stretch | Browser voice; "book another" |

If time runs short, cut in this order: FAQ topics beyond `insurance`/`visit_length`/`urgency`, `np_pa`, `more` pagination, language/gender filters (keep name filter and preference-vs-speed).

## 9. Verification
1. `pytest -q`: slot engine (merge/subtract/find_slots), booking agent (double-book, idempotent retry, slot_taken, filters), guard, conversation (every state-table row, every negotiation rule, FAQ routing, turn budget, unclear never books).
2. CLI: "my knee hurts" -> Orthopedics -> "yes" -> name -> "Tuesday morning" -> 3 offers -> "the second one" -> read-back -> "yes" -> confirmation; row appears in `appointments.csv`.
3. CLI scenario 4: "What's your first available?" -> 3 soonest -> "Saturdays?" -> honest no, nearest offered -> "Tuesday or Thursday after 3" -> new offers -> "none of those" -> "Wednesday works" -> offers -> "the first" -> "yes" -> booked.
4. CLI scenario 5: "Do you have a female doctor who speaks Spanish?" -> filtered offers; soonest filtered slot is 4 days after the department's soonest -> agent states both and asks -> "I'll wait for her" -> booked with her. Re-run answering "whoever is soonest" -> booked with the soonest doctor.
5. CLI: mid-OFFER "how long is the visit?" and "is there a cancel fee?" -> FAQ answers, same 3 offers repeated, state unchanged in the trace.
6. Two sessions pick the same slot: the second gets `slot_taken` and a new offer; one row in the CSV.
7. "chest pain" -> 911 line, call ends, no LLM call in the trace.
8. "I need a refill" -> another-team script, call ends.
9. "I feel off" -> Primary Care proposed -> "no" -> the 5 listed -> "none of those" -> "Connecting you with a human now", state DEFERRED, trace reason `dept_unmatched`.
