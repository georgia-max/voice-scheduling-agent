# Voice Appointment-Booking Agent: System Design (3-hour prototype)

## 1. Requirements

### Context
A patient talks to an AI scheduling agent, is routed to one of 5 hospital departments, then **negotiates and books an appointment slot**. The booking conversation is the focus.

The agent is built on an agentic framework, **Pydantic AI**. An LLM agent runs the conversation and decides which read-only lookups to call (search slots, list doctors, FAQ). Code keeps the three safety gates: the red-flag check before any LLM call, the explicit "yes" to a code-written read-back, and the booking write. Anything that is not a booking is deferred with a short script and the call ends.

### Assumptions (agreed)
- The caller is the patient and books for themselves.
- One hospital, one location. Every doctor takes the patient's insurance and is taking new patients. No referral needed.
- Demo week is fixed: "now" is Monday 2026-12-07 00:00, and searches cover two weeks (Mon Dec 7 - Sun Dec 20). No timezones. Weekday hours only, so "Saturdays?" gets the nearest weekday slots.
- Seed data: ~8 doctors across 5 departments, at least one NP, two languages besides English, mixed genders, weekday hours only.

### Functional requirements
| # | Requirement | Scenario it serves |
|---|---|---|
| F1 | Map a free-text complaint to one of 5 departments (Primary Care, Neurology, Orthopedics, ENT, Cardiology); the agent proposes one and the patient confirms it in conversation | 1, 2 |
| F2 | Collect the patient's full name and availability in natural language; offer up to 3 real free slots at a time | 1, 4 |
| F3 | Search again on every new constraint ("Saturdays?", "after 3", "actually Wednesday"); say honestly when a window has nothing and offer the nearest | 4 |
| F4 | Filter doctors by facts (name, gender, language, role, focus); read facts, never recommend | 5 |
| F5 | Make the preference-vs-speed trade-off explicit; never switch doctors silently | 5 |
| F6 | Answer side questions with the fixed FAQ text, word for word, and return to booking | 6 |
| F7 | Book only after an explicit "yes" to a code-written read-back of patient, doctor, day, time and department; booking is idempotent; no double-booking | all |
| F8 | Red-flag keywords end the call with the 911 line before any LLM call; the agent can also end the call with the same line for an emergency the keywords miss | 3 |
| F9 | Non-booking requests (refill, someone else, cancel or reschedule, billing) end the call with the "another team" script | 7 |
| F10 | Every turn, agent run, tool call and phase change is traced to jsonl | all |

### Patient scenarios
| # | Patient says | Agent does | Ends in |
|---|---|---|---|
| 1. Clear complaint | "My knee hurts when I climb stairs" | Proposes Orthopedics, gets a yes, asks name and times, offers, reads back, books | BOOKED |
| 2. Vague complaint | "My head hurts", "I feel off" | Proposes the best-fit department (or lists the 5 if too vague); if rejected, lists the 5 once; still unclear -> hands off to a human | BOOKED or DEFERRED |
| 3. Emergency | "Worst headache of my life", "chest pain" (keywords); "one side of my face is drooping" (no keyword) | Keywords: guard fires before any LLM call. No keyword: the agent ends the call with the same 911 line | ESCALATED |
| 4. Hard scheduling | "First available?", "Only Tue/Thu after 3", "Saturdays?", "actually Wednesday" | Searches again each time, 3 offers per turn, honest about empty windows, handles "none of those", "anything later?" | BOOKED |
| 5. Picking the doctor | "Female doctor?", "Speaks Spanish?", "Who handles migraines?", "Is that an MD?", "Whoever is soonest" | Filters by CSV facts, reads them, states the wait trade-off | BOOKED |
| 6. Side questions | "Cancellation list?", "How long is the visit?", "Cancel fee?", "Video visit faster?", "Should I go to urgent care?" | Fixed FAQ text, then back to booking | continues |
| 7. Not a booking | "I need a refill", "it's for my kid", "cancel my appointment", "billing question" | "Another team handles that", call ends | DEFERRED |

### Non-functional requirements
| Attribute | Target for the prototype | Why |
|---|---|---|
| Turn latency (text) | < 4 s per agent reply, p95 | One agent run per turn: 1-3 model requests (lookups, then the output) |
| Turn latency (voice, stretch) | < 6 s mic-stop to audio-start | STT + text turn (< 4 s) + TTS (~1 s target for a one-or-two-sentence reply, §3.8) |
| Correctness | 0 double-bookings; 0 bookings without explicit yes; 0 LLM calls after a red flag; 0 offered slots that no lookup returned | Enforced by code (validators, controller), verified by tests, not by prompt |
| Conversation length | Booked in <= 8 patient turns for scenarios 1 and 4; hard stop at 14 patient turns | Voice calls must end |
| Availability / scale | Single process, one call at a time; CSV as the store | 3-hour prototype |
| Cost | Pennies per call; prompt caching on; model swappable via env var | OpenRouter, Sonnet-class default |
| Privacy | Demo data only; no real PHI in traces | Prototype |

### Constraints
- 3 hours of build time, one engineer. Python 3.11+ (Pydantic AI requires it), pytest; layout and test style follow the onsite packet (class-grouped tests, `requirements.txt`, `check.sh`).
- Agent framework: Pydantic AI, `pydantic-ai>=2.78,<3` (2.78.0 checked on 2026-12-03: has the `openrouter:` provider and the `Caching()` capability).
- All model calls through OpenRouter (Pydantic AI model string `openrouter:<slug>`, key in `OPENROUTER_API_KEY`); slug in `BOOKING_MODEL`. Voice output (stretch) uses the same key: TTS model in `TTS_MODEL`, voice in `TTS_VOICE` (§3.8).
- Reuse kit 01's `merge_intervals`, `subtract`, `find_slots`.

### Goals / anti-goals
- Goals: a patient with messy, changing availability leaves with a booked slot in under ~8 turns; zero double-bookings; red flags end the call before any LLM call. The LLM decides what to look up and how to talk; code decides what gets written.
- Anti-goals: the LLM writes to the store or calls `book`; the LLM offers or proposes a slot that no lookup returned in this call; a booking without an explicit "yes" to the code-written read-back; the LLM ranks or recommends doctors; FAQ policy text reworded.

### Out of scope
- Multi-turn medical triage (danger and narrowing questions). The agent may catch an emergency the keywords miss, but this is not guaranteed and is only spot-checked by live scenarios; a known limitation.
- Cancel or reschedule an existing appointment; waitlists; video visits; multiple locations; insurance checks.
- Real telephony (Twilio), auth, multi-hospital, real EHR, production scale, clinical validation of the department mapping.

## 2. High-level design

### Component diagram
```
 Browser mic ──► STT ──► text                                                   (stretch)
                          │
                 [1 Red-flag guard]  keywords, every turn, before any LLM ──match──► ESCALATED (911 line, end)
                          │
                 [2 Call controller]  code: phase, turn budget, slot registry, fixed scripts, booking
                          │
         phase TALKING    │                               phase CONFIRM_SLOT
                          ▼                                        ▼
  [3 Scheduling assistant]  Pydantic AI agent        [4 Confirm agent]  Pydantic AI, no tools
     tools the LLM picks (read-only):                   text ──► yes | no | unclear
       find_slots, list_doctors, faq                           │ yes
     one output per turn, validated by code:                   ▼
       say | offer | propose_booking | end_call         controller calls book() (idempotency key, 3 tries)
                          │                                        │
                          └──── lookups ────┐      ┌──── book ─────┘
                                            ▼      ▼
                               [5 Booking agent]  deterministic: find_slots, soonest,
                                                  list_doctors, book ──► CSV "DB"
                          │
                 reply text ──► TTS (§3.8) ──► Browser speaker                  (stretch)
                 [6 Trace]  jsonl: turn, agent run, tool call, phase change, latency
```

| Component | File | Owns | Never does |
|---|---|---|---|
| 1. Red-flag guard | `guard.py` | Emergency phrases on every turn | Call the LLM |
| 2. Call controller | `call.py` | Phases, turn budget, the slot registry, rendering offers and the read-back, confirm-then-book, booking retries, fixed scripts | Write free text; pick a slot |
| 3. Scheduling assistant | `assistant.py` | The conversation: department, name, availability, which lookup to call, what to say | Write data; call `book`; offer a slot it was not given |
| 4. Confirm agent | `confirm.py` | Classifying the reply to a read-back as yes, no or unclear | Anything else |
| 5. Booking agent | `booking_agent.py` + `slots.py` + `db.py` | Real free slots, idempotent booking, doctor facts | Use an LLM |
| 6. Trace | `trace.py` | jsonl of turns, runs, tool calls, latency | Store real PHI |
| FAQ | `faq.py` + `data/faq.yaml` | Fixed policy text | Change wording per call |
| Model setup | `llm.py` | OpenRouter model string from env | Hold business logic |

### Data flow for one patient turn
1. Text arrives (CLI, or STT in the stretch).
2. Guard scans it. Match -> trace, 911 script, phase ESCALATED. Stop.
3. The 15th patient turn without a booking -> DEFERRED (callback script). Stop.
4. **Phase TALKING.** The controller runs the scheduling assistant once. Inside that one Pydantic AI run the model may call lookups (each result is added to the slot registry and traced), then returns exactly one typed output. Output validators check it against the registry; a bad output gets `ModelRetry` and the model fixes it inside the same run.
5. The controller acts on the output: `say` -> speak the text; `offer` -> render the intro plus numbered slot labels written by code; `propose_booking` -> phase CONFIRM_SLOT and speak the code-written read-back; `end_call` -> fixed script, terminal.
6. **Phase CONFIRM_SLOT.** The confirm agent classifies the reply. yes -> `book()` -> BOOKED script, or `slot_taken` -> back to TALKING and the assistant re-offers in the same turn. no -> the slot is declined, back to TALKING with the patient's words. unclear -> re-ask the read-back; never books.
7. Trace writes the turn: `{session, turn, phase_before, phase_after, output_kind, latency_ms}`.
8. Voice stretch: the reply text goes to `speak` (§3.8) after the turn is decided.

### Storage choices
CSV files, read on start and appended on book. Chosen for a 3-hour prototype with one call at a time. The booking agent is the only writer; `book()` re-reads `appointments.csv` before writing so a second session cannot take the same slot. See §4 for what replaces this.

### Agents and their tools

Every agent reaches the outside world **only** through what it is handed: a dataclass of plain callables, the pattern from kit 01 (`Tools(parse_intent, find_slots, book)`). Any function, lambda, bound method or callable object with the same signature can fill a field. For the Pydantic AI agents that dataclass is the agent's `deps`: each `@assistant.tool` is a thin adapter that calls `ctx.deps.tools.<name>`, so swapping a lookup never touches the agent. One module, `wiring.py`, plugs the real implementations in; tests swap one field with `dataclasses.replace(tools, book=...)`.

| Agent | Kind | Its tools | Real implementation | Test stand-in | Example swap later |
|---|---|---|---|---|---|
| Scheduling assistant (`assistant.py`) | Pydantic AI agent; the LLM picks the tools | `AssistantTools` (in `deps`): `find_slots`, `soonest`, `list_doctors`, `faq`. All read-only | `BookingAgent` methods, `FAQ.answer` | a `BookingAgent` over `memory_tools`; the model scripted with `FunctionModel` | lookups -> a scheduling service API |
| Confirm agent (`confirm.py`) | Pydantic AI agent, no tools | none; output `Confirm` | OpenRouter model | `FunctionModel`, or a lambda in `CallTools` | a cheaper model |
| Call controller (`call.py`) | code | `CallTools`: `red_flag`, `respond`, `confirm`, `book`, plus the `AssistantTools` it puts in `deps` | `guard.check`, `run_assistant(...)`, `run_confirm(...)`, `BookingAgent.book` | lambdas, `FakeBook` (timeouts) | keyword guard -> classifier; `book` -> HTTP call |
| Booking agent (`booking_agent.py`) | code, no LLM | `BookingTools`: `load_doctors`, `load_schedule`, `load_appointments`, `append_appointment`, `now` | `csv_tools(data_dir)` | `memory_tools(...)` (shared lists to test races) | CSV -> Postgres, or an EHR's FHIR `Slot`/`Appointment` API |
| Voice layer (stretch, `voice/`) | code | `VoiceTools`: `transcribe(audio) -> str`, `speak(text) -> bytes` | `transcribe`: hosted STT (model not chosen yet); `speak`: `openrouter_tts(TTS_MODEL, TTS_VOICE)`, §3.8 | fixed strings / fixed bytes | another TTS slug via env var (e.g. `elevenlabs/eleven-flash-v2.5`) |
| Trace | code | `trace(event: dict) -> None`, given to the controller and the assistant's `deps` | `jsonl_sink(path)` | `events.append` | OpenTelemetry / Logfire |

Signatures (positional):
```
# CallTools: the controller's tools
red_flag(text) -> str | None
respond(text, deps: AssistantDeps, history) -> (AssistantOutput, history)   # one assistant run; raises AgentFailed
confirm(text, read_back: str) -> Confirm{answer: yes|no|unclear}            # raises AgentFailed
book(slot_id, idempotency_key, patient) -> BookResult{booked|slot_taken|unknown_slot, appt_id}   # may raise ToolTimeout

# AssistantTools: the assistant's tools, in deps.tools
find_slots(department, windows: list[Window], n, doctor: DoctorFilter | None) -> list[OfferedSlot]   # first n, by (start, doctor_id)
soonest(department, doctor: DoctorFilter | None) -> OfferedSlot | None
list_doctors(department | None, doctor: DoctorFilter | None) -> list[Doctor]                     # None = every department
faq(topic, values: dict) -> str
```

What the LLM sees: three tools (the `@assistant.tool` adapters) and four outputs.
```
find_slots(department, windows, doctor=None, more=False) -> {slots: [{slot_id, label}], note}
    up to 3 slots; never returns a declined slot; more=True skips slots already shown;
    empty window -> the 3 nearest outside it, with a note saying so;
    doctor filter whose soonest is > 2 days after the department's soonest -> a note stating both
list_doctors(department=None, doctor=None) -> [{name, department, role, gender, languages, focus}]
faq(topic, department=None) -> str        fixed text, to be said word for word

say(text)                                 anything that is not an offer: questions, FAQ answers, facts
offer(intro, slot_ids)                    1-3 slot ids from this call's lookups
propose_booking(slot_id, patient_name)    the patient picked a slot
end_call(reason)                          emergency | non_booking | someone_else | existing_appointment | never_mind | dept_unmatched
```

Rules:
- The controller imports only types and exceptions from other modules. It never constructs an `Agent`, a model or a `BookingAgent`.
- The assistant's tools are read-only. `book` is not in `AssistantTools`; nothing the LLM outputs is written without the controller's read-back and an explicit yes.
- The booking agent never opens a file; it calls `load_*` / `append_appointment`. `load_appointments` is called fresh before every search and every write.
- `AgentFailed` (from `respond` / `confirm`) and `ToolTimeout` (from `book`) are the only exceptions the controller handles; anything else is a bug and propagates.

HTTP API (stretch only): `POST /turn {session_id, audio|text} -> {text, audio, phase}`; one FastAPI route plus a static page. `audio` in the response is WAV bytes from `speak`, or `null` when TTS failed (§3.8).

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

In memory:
- `Window{day: mon..sun|any, part: morning|afternoon|evening|any}` with morning 08:00-12:00, afternoon 12:00-17:00, evening 17:00-20:00.
- `OfferedSlot{slot_id = f"{doctor_id}:{start.isoformat()}", doctor, start, end}` with `label()` like "Tue Dec 8, 8:00 AM with Dr. Emily Chen".
- `DoctorFilter{name?, gender?, language?, role?}`. 30-minute slots on a 15-minute grid.
- `CallState` (one per call, in the assistant's `deps`): `seen` (slot_id -> OfferedSlot, every slot a lookup returned), `offered` (the current offer's ids), `shown` (every id offered so far), `declined` (ids refused at read-back), `faq_said` (FAQ texts fetched in the current run), `note` (one line the controller sets for the next run), `patient`, `pending` (the slot being read back).
- `AssistantDeps{tools: AssistantTools, state: CallState, trace}`.

### 3.2 The booking conversation

Phases (code-owned):
```
TALKING ──propose_booking──► CONFIRM_SLOT ──yes, booked──► BOOKED
   ▲                              │
   └──── no  /  slot_taken ───────┘          unclear ─► read-back again (stays)
TALKING ──end_call──► DEFERRED, or ESCALATED when reason = emergency
ESCALATED (guard) and DEFERRED (turn budget, agent failure, booking failure) are reachable from every phase; all three end phases are terminal.
```

**What the assistant is told** (instructions). These are prompt behavior, checked by the live scenarios in §9, not by unit tests.
- Static:
  - It is the scheduling line for one hospital and only books new appointments for the caller.
  - The 5 departments with 2-3 example complaints each (a draft, not clinically reviewed).
  - Flow: understand the complaint -> propose one department and get a yes -> if rejected, list the 5 once; still unclear -> `end_call(dept_unmatched)` -> ask for the full name -> ask for days, times and any doctor preference -> `find_slots` -> `offer` -> when the patient picks, `propose_booking`.
  - Refill, billing, cancel or reschedule, or booking for someone else -> `end_call` with that reason. Anything that sounds like an emergency -> `end_call(emergency)`.
  - Never rank or recommend doctors; read facts from `list_doctors`. "Whoever is soonest" drops a doctor preference; nothing else does.
  - When `find_slots` returns a note, say it and let the patient choose.
  - A new constraint replaces the old one ("actually Wednesday" means Wednesday only). Clock times become parts of day. Slots are 30 minutes.
  - Side question -> call `faq` and say its text word for word, then go back to booking.
  - Never state a time or doctor that a lookup did not return.
  - Replies are spoken: one or two short sentences.
- Dynamic (`@assistant.instructions`, rebuilt from `CallState` on every run): the demo date; the current offer, numbered, with slot ids; the slots declined at read-back; the controller's note (for example "The slot you proposed was just taken by another caller. Apologize and offer other times.").

**What code enforces:**
| Rule | Where | On violation |
|---|---|---|
| `offer` has 1-3 ids, each in `seen`, none declined | `offer` output validator | `ModelRetry` |
| `propose_booking` id is in `seen` and not declined; `patient_name` is not blank | output validator | `ModelRetry` |
| An FAQ text fetched this run appears word for word in `say.text` or `offer.intro` (an FAQ answer that leads to slots goes in the offer's intro) | output validator | `ModelRetry` |
| Times and doctor names in an offer come from code labels | controller renders the offer | cannot happen |
| Book only after the confirm agent returns yes to the code read-back | controller | never books |
| Departments, days, parts of day, FAQ topics and end reasons are enums | tool and output schemas | validation error, model retries |
| Declined slots are never returned; `more` skips shown slots; an empty window widens with a note; the trade-off note | `find_slots` adapter | cannot happen |
| At most 6 model requests per assistant run | Pydantic AI `UsageLimits` | `AgentFailed` |
| Turn budget: every patient message counts, read-back re-asks included; turns 1-14 are served, a 15th without a booking is not | controller | DEFERRED (callback script) |

**Preference vs. speed is the patient's call, made explicit.** When `find_slots` has a doctor filter and that doctor's soonest slot is more than 2 days after the department's soonest, the adapter adds a note stating both ("Dr. Maria Lopez's first opening is Fri Dec 11; the soonest in Neurology is Mon Dec 7 with Dr. Anil Patel"). The assistant says it and asks. The read-back always names the doctor, so a switch can never be silent. This prevents the classic bad outcome: the patient wanted their doctor and got someone else.

### 3.3 Side questions: FAQ table (fixed text in `data/faq.yaml`, returned by the `faq` tool)
| Topic | Patient asks | Answer (demo values) |
|---|---|---|
| `waitlist` | "Cancellation list?", "Call me if something opens?" | "I can't add you to a waitlist on this line. The soonest I have is {soonest}." |
| `visit_length` | "How long will it take?" | "Appointments are 30 minutes." |
| `arrival` | "Arrive early for paperwork?" | "Please arrive 10 minutes early." |
| `fasting` | "Do I need to fast?" | "The doctor's office will tell you. In case you need to, here are the earliest morning slots." |
| `cancel_policy` | "Fee if I cancel?", "How much notice?" | "No fee with 24 hours' notice." |
| `insurance`, `new_patients`, `referral` | "In-network?", "Taking new patients?", "Need a referral?" | "Yes, every doctor here takes your plan, is taking new patients, and no referral is needed." |
| `location` | "Which office is closest?", "Parking?" | "We're one location, {address}, with free parking." |
| `video_visit` | "Is a video visit faster?" | "I can only book in-person visits on this line." |
| `np_pa` | "Can I see the NP to get in sooner?" | "Yes, {np} is a nurse practitioner in {dept}. Their soonest opening is {soonest}." (or "We don't have a nurse practitioner in {dept}.") |
| `bundle` | "Labs same day?", "Book my follow-up now?", "My kid back to back?" | "I can book one appointment for you on this call. Let's finish yours first." |
| `urgency` | "It's getting worse, nothing sooner?", "Should I go to urgent care?" | "If you feel this is an emergency, please call 911. I can't give medical advice. The soonest I have in {dept} is {soonest}." |
| `same_doctor`, `who_took_over` | "Whoever I saw last time", "My doctor left, who took over?" | "I don't have your visit history on this line. If you know the doctor's name I can look for them." |

The `faq` adapter fills `{soonest}`, `{np}`, `{dept}`, `{address}` from the booking agent. Where an answer points to slots (`fasting`, `urgency`, `waitlist`, `np_pa`), the assistant follows it with a `find_slots` call and an `offer`, in the same run. A question with no topic -> the assistant says it doesn't have that information.

### 3.4 Scripts (fixed text, written by code, never by the LLM)
- Greeting: "Hi, this is the scheduling line. What can I help you with today?"
- Offer: "{intro} 1. {label}. 2. {label}. 3. {label}. Which works for you?"
- Read-back: "To confirm: {patient}, {label} in {department}, 30 minutes. Shall I book it?"
- Read-back again (unclear): "Sorry, I need a yes or a no. Shall I book {label}?"
- BOOKED: "You're booked: {label}. Your confirmation number is {appt_id}. Goodbye."
- Didn't catch it (first agent failure): "Sorry, I didn't catch that. Could you say it again?"
- ESCALATED (guard or `end_call(emergency)`): "This may be an emergency. Please hang up and call 911 now. Goodbye."
- DEFERRED (`non_booking`, `someone_else`, `existing_appointment`): "That's handled by another team, and I can only book new appointments. I'll pass your request along. Goodbye."
- DEFERRED (could not finish: turn budget, second agent failure, booking failure): "I wasn't able to find a slot that works today. Our scheduling desk will call you back. Goodbye."
- DEFERRED (`dept_unmatched`): "I wasn't able to match you to a department today. Connecting you with a human now." No telephony in the prototype, so the call ends here and the trace records the reason; a live transfer comes with Twilio (§6, item 7).
- DEFERRED (`never_mind`): "No problem. Goodbye."
- Any turn after an end phase: "This call has ended."

### 3.5 Red-flag guard
Regex list from kit 01 plus: worst headache, slurred speech, one-sided weakness or numbness, vision loss, coughing up blood, passed out / fainting, suicidal language, overdose. Runs on every turn before any LLM call, in every phase. Match -> ESCALATED, no further processing. The assistant's `end_call(emergency)` is a second line for paraphrases; it never replaces the guard.

### 3.6 Agent framework and model access
- Pydantic AI, two agents:
  - `assistant`: `deps_type=AssistantDeps`; tools `find_slots`, `list_doctors`, `faq`; `output_type` = the four outputs, each a named `ToolOutput` (`say`, `offer`, `propose_booking`, `end_call`). There is no plain `str` in the union, so every run ends in a typed output. 2 retries for tools and 2 for output.
  - `confirm_agent`: no tools, `output_type=Confirm`.
- Model: `openrouter:<slug>`, slug from `BOOKING_MODEL`, default a Claude Sonnet slug verified against openrouter.ai/models at build time. Key from `OPENROUTER_API_KEY`, never committed. Both agents use the same model for now.
- `Caching()` capability on both agents: OpenRouter's Anthropic routes cache nothing unless asked.
- History: the controller keeps `result.all_messages()` and passes it as `message_history` on the next run. Code-written text (offer list, read-back) is not in the history; the dynamic instructions carry the current offer and the declined slots instead.
- `UsageLimits(request_limit=6)` on every assistant run.
- Tests: `pydantic_ai.models.ALLOW_MODEL_REQUESTS = False` in `conftest.py`. `FunctionModel` scripts the model's tool calls and outputs, so adapters, validators and the controller are tested with no key. Live scenario checks (`pytest -m live`, skipped without a key) run the §9 scenarios against the real model.
- One live smoke call in the first 30 minutes of the build.

### 3.7 Error handling and retries
| Failure | Handling |
|---|---|
| Red-flag match | Fixed script, ESCALATED, no LLM call (fail closed) |
| Assistant output fails a validator, or a tool gets bad arguments | `ModelRetry` inside the same run, up to 2 retries |
| Retries used up, usage limit hit, model or network error (`AgentFailed`) | First time: "didn't catch that", history unchanged. Second time in a row: DEFERRED (callback script). All traced |
| Confirm agent fails | Treated as unclear: read-back again; never books |
| `find_slots` finds nothing in the window | The adapter returns the 3 nearest outside it, with a note |
| `book()` -> `slot_taken` (another session took it) | Slot added to `declined`, note set, back to TALKING; the assistant runs in the same turn and re-offers |
| `book()` timeout | Retry up to 3 times with the same idempotency key (`{session}:{slot_id}`); then DEFERRED |
| `book()` -> `unknown_slot` | Internal bug: trace at error level, DEFERRED |
| A 15th patient turn without a booking | DEFERRED (callback script) |
| TTS error, or no audio within 10 s (voice stretch) | Send the text with `audio: null`; the page shows it. Phase is unchanged; traced as `tts_failed` |

### 3.8 Voice output: TTS model (stretch)
The TTS model only speaks the agent's replies. It does not run the conversation, book appointments, or touch a phone system or EHR. It sits behind `VoiceTools.speak(text) -> bytes`, so swapping it changes nothing else.

| Setting | Value |
|---|---|
| Model | `google/gemini-3.8-flash-lite-tts` (env `TTS_MODEL`), the fast, high-throughput member of the Gemini 3.8 TTS family. Fallback: `google/gemini-3.8-flash-tts` (same voices) |
| Endpoint | `POST https://openrouter.ai/api/v1/audio/speech`, same `OPENROUTER_API_KEY` as the LLM |
| Voice | `Kore` (env `TTS_VOICE`); the model offers 12 (Zephyr, Puck, Charon, Kore, Fenrir, Leda, ...) |
| Style | `instructions`: "Speak clearly, calmly, and warmly. Use a natural pace." |
| Format | `wav` for the browser demo: the `<audio>` element plays it as returned. `pcm` when Twilio arrives (§6, item 7). The model offers only these two |

Model, voices and formats checked against `GET /api/v1/audio/speech/models` on 2026-12-03; re-check at build time, as with `BOOKING_MODEL`.

Example request:
```
curl https://openrouter.ai/api/v1/audio/speech \
  -H "Authorization: Bearer $OPENROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  --output reply.wav \
  -d '{
    "model": "google/gemini-3.8-flash-lite-tts",
    "input": "I can help you find an appointment. What day works best for you?",
    "voice": "Kore",
    "instructions": "Speak clearly, calmly, and warmly. Use a natural pace.",
    "response_format": "wav"
  }'
```

Rules:
- **Fixed scripts are pre-recorded.** The greeting, the 911 line and every §3.4 script without a `{placeholder}` (the DEFERRED scripts, "didn't catch that", "This call has ended.") are rendered once with the request above and committed as `voice/scripts/*.wav`. A red-flag turn plays the committed file, so no model call follows a red flag in voice either (F8), and the 911 line plays even when OpenRouter is down. A test fails if such a script has no WAV file.
- **Dynamic replies** (the assistant's `say`, rendered offers, the read-back, BOOKED) get one TTS call per turn.
- **TTS never changes the phase.** The controller has already decided the turn before `speak` runs. On error or timeout the patient gets text (§3.7).
- **Latency:** TTS target ~1 s for a one-or-two-sentence reply, measured in the first live call; it is the last step of the < 6 s voice budget. Measured 2026-12-03 with flash-lite: 1.4 s (22 chars), 2.8 s (104 chars), 3.7 s (a 3-slot offer, 190 chars). The 3 s cut-off sent most replies as text only, so the TTS timeout is 10 s; an offer turn takes about 6 s end to end.
- **Privacy:** the reply text, which can include the patient's name and slot, goes to Google through OpenRouter. Demo data only.
- **STT (input):** the browser demo uses the browser's own speech recognition (Web Speech API; Chrome and Safari, and Chrome sends the audio to Google), and the page sends the transcript to `POST /turn` as text. Push-to-talk, never an always-on mic: Speak starts listening and keeps listening through pauses; the caller presses Confirm to send what is shown, or Cancel. A server-side `transcribe` (hosted STT) is still not chosen; `POST /turn` with `audio` returns 501 until it is.
- **Silence:** 10 s after the agent stops speaking with nothing typed or said, the page calls `POST /idle` and the agent says the pre-recorded "Are you still there? Take your time; I'm here when you're ready." Once per silence (re-armed by the caller's next turn); not a turn, no LLM call, traced as `idle_prompt`.

## 4. Scale and reliability

**Load (prototype):** one call at a time; one assistant run per turn with 1-3 model requests; ~8 turns; ~20 model requests per call, under 30k input tokens with caching.

**What breaks first as load grows, and the replacement:**
| Prototype choice | Breaks when | Replace with |
|---|---|---|
| CSV append with re-read before write | Two processes book at once | Postgres with a unique index on `(doctor_id, start)` and a transaction around check-and-insert; keep the idempotency key column |
| Call state and message history in process memory | More than one worker, or a dropped call needs resuming | Session store (Redis) keyed by `session_id`; Pydantic AI history serializes with `ModelMessagesTypeAdapter` |
| Single-process CLI / FastAPI | Many concurrent calls | Stateless API workers behind a load balancer; booking agent as its own service |
| Keyword red-flag guard plus the LLM's `end_call(emergency)` | Paraphrased emergencies | Rules + small classifier, tuned for recall; every escalation reviewed and fed back (see packet `SYSTEM_DESIGN.md`) |
| Fixed FAQ | Policies differ by clinic | Config per health system; FAQ as retrieval over policy docs with citations |
| Full history every run | Calls past ~20 turns | Trim old turns with a history processor; the dynamic instructions already carry the state that matters |

**Failover rule:** when the LLM, the guard, or the store is unavailable, the agent defers to a human (fail closed). It never books on uncertainty.

**Monitoring (from the trace):** per-turn latency p50/p95 by model request, tool call and TTS call; model requests and tool calls per turn; validator retries by rule; runs hitting the usage limit; `tts_failed` rate; escalation rate (guard vs `end_call`); deferral rate by reason (`non_booking`, `someone_else`, `existing_appointment`, `dept_unmatched`, `turn_budget`, `agent_failed`, `book_failed`); booking completion rate; `slot_taken` rate; turns-to-booking distribution. Alerts in production: completion rate drop, validator-retry spike, any `unknown_slot`.

## 5. Trade-off analysis

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Agent framework | Pydantic AI | LangGraph; OpenAI Agents SDK; hand-rolled loop | `deps` is our tools-dataclass pattern; typed outputs with validators and `ModelRetry`; `FunctionModel` tests run offline; OpenRouter built in. Cost: Python 3.11+, one more dependency |
| Who drives the conversation | The LLM agent picks lookups and wording; code validates every output and owns the booking write | Code state machine with LLM extract and phrase (previous draft); the LLM with `book` as a tool | Flexible, natural conversation; the safety rules stay in code. Cost: conversational rules (confirm the department, when to ask the name) are prompt behavior, checked by live scenarios rather than unit tests |
| How booking is gated | `propose_booking` output -> code read-back -> confirm agent yes -> code calls `book` | `book` as an approval-gated tool (`requires_approval`, `DeferredToolRequests`) | Same safety; this keeps `book` out of the LLM's tool list entirely and the BOOKED text code-written. Cost: none at this size; the approval form fits once there are more write tools |
| Booking engine | Deterministic module; the LLM never touches the CSV | An LLM agent with CSV tools | No invented slots, no double-booking; testable without a key |
| Triage depth | One department, proposed by the agent, confirmed by the patient | Protocol-table triage with danger and narrowing questions | Fits the 3-hour budget and the booking focus. Cost: hidden emergencies rely on keywords plus the LLM's judgement; stated limitation |
| Side questions | Fixed FAQ text via the `faq` tool, said word for word (validator) | LLM free-form answers | Policies stay reviewable and never invented. Cost: unmapped topics get "I don't have that" |
| Doctor choice | Facts only (role, gender, language, focus); the patient picks; trade-off stated | Agent recommends | Avoids liability and bias; the trade-off note fixes the real complaint (booked with the wrong doctor) |
| Store | CSV | SQLite/Postgres | Zero setup; swap path is in §4 |
| How agents reach the world | A dataclass of plain callables per agent, wired in one place; for LLM agents it is the `deps` | Agents construct their own clients | Any piece swaps without touching an agent (CSV -> Postgres, keyword guard -> classifier, model A -> model B); every failure is a one-line fake in a test |
| LLM access | OpenRouter through Pydantic AI's `openrouter:` provider | Direct Anthropic | One key for every model; easy A/B. Cost: Anthropic-only features depend on OpenRouter passing them through |
| Voice | Stretch, behind two interfaces | Build first | The text loop is the deliverable; voice adds vendor setup risk |
| TTS model | `google/gemini-3.8-flash-lite-tts` through OpenRouter | A dedicated voice vendor account (ElevenLabs, Deepgram) | Same key as the LLM, no second vendor to set up; built for speed and throughput. The slug is an env var, so `elevenlabs/eleven-flash-v2.5` or `deepgram/aura-2` (both on OpenRouter) is a one-line swap. Cost: output is `pcm` or `wav` only, so the phone path needs a transcode step |

## 6. What to revisit as the system grows
1. **Clinical triage.** Add danger and narrowing questions once a clinician can review them; they become assistant instructions plus a guard upgrade.
2. **Real constraints.** Insurance networks, multiple locations, referrals, new-patient status: each becomes a filter field on `find_slots` and an FAQ entry becomes a data lookup.
3. **More write actions.** Cancel, reschedule, waitlist: move writes to approval-gated tools so each one pauses for the controller's yes.
4. **Patient history.** "Whoever I saw last time" needs identity verification and an EHR read (FHIR); `DoctorFilter.name` is where it plugs in.
5. **Red-flag recall.** Keyword guard -> rules + classifier with a reviewed test set; target ~100% recall, accept false escalations.
6. **Store and concurrency.** CSV -> Postgres with unique `(doctor_id, start)`; the idempotency key is already in the schema.
7. **Telephony.** Browser mic -> Twilio media streams; the `transcribe`/`speak` interfaces stay. `speak` switches to `response_format: pcm` and transcodes to the 8 kHz μ-law audio Twilio media streams carry; the no-department handoff (§3.4) becomes a real transfer. Pydantic AI realtime sessions (`agent.realtime()`) could later reuse the assistant's tools for speech-to-speech.

## 7. Builder's calls (not individually confirmed)
- 30-minute slots on a 15-minute grid; part-of-day boundaries above; offers of 3; 14-turn budget; 2-day preference-vs-speed threshold; 6 model requests per run; 2 tool and 2 output retries.
- Caller is the patient; "for someone else" defers; a bundling question gets the FAQ line and the call continues.
- Department proposal, the one listing of the 5, and when to ask the name live in the prompt.
- A confirm-agent failure counts as unclear. The patient's name is only checked for being non-blank.
- The assistant can end the call for an emergency the keywords miss.
- Doctor facts limited to role, gender, languages, focus. No ratings, manner, or visit history.
- Department examples in the prompt are a draft, not clinically reviewed. FAQ answers are demo values.
- Tracing: our jsonl trace is the record tests check. Logfire (`logfire.instrument_pydantic_ai()`) is not wired in yet.
- Voice: `Kore`, `wav` for the browser, 3 s TTS timeout, ~1 s TTS target, fixed scripts as committed WAV files.

## 8. Time plan (3h)
| Time | Work |
|---|---|
| 0:00-0:30 | Seed CSVs + faq.yaml, `slots.py` port, `db.py`, `booking_agent.py` (find_slots / soonest / book / list_doctors with filters), unit tests incl. double-book and idempotency |
| 0:30-0:50 | `guard.py`, `faq.py`, `trace.py`, `llm.py`; live smoke call through OpenRouter |
| 0:50-1:40 | `assistant.py`: deps, the 3 tool adapters (registry, declined, `more`, widening, trade-off note), the 4 outputs and their validators, dynamic instructions; `FunctionModel` tests |
| 1:40-2:20 | `confirm.py` + `call.py`: phases, offer rendering, read-back, confirm-then-book, booking retries, `slot_taken`, turn budget, agent failures; tests |
| 2:20-2:45 | `wiring.py`, CLI, live scenario checks, README |
| Stretch | Browser voice (§3.8); "book another" |

If time runs short, cut in this order: live checks beyond scenarios 1, 3, 4 and 5; `np_pa`; `more`; language and gender filters (keep the name filter and the trade-off note).

## 9. Verification
1. `./check.sh` (offline, no key): slot engine; booking agent (double-book, idempotent retry, `slot_taken`, filters); guard; FAQ; assistant adapters and validators under `FunctionModel` (invented slot rejected, declined slot rejected, 4 slots rejected, reworded FAQ rejected, each followed by a corrected retry); controller (red flag makes no LLM call, unclear never books, timeout after commit never double-books, `slot_taken` re-offers in the same turn, turn budget, agent failure re-asks then defers).
2. `pytest -m live` (needs `OPENROUTER_API_KEY`): scenarios 3-11 below end in the expected phase; a booked row matches the read-back.
3. CLI: "my knee hurts" -> Orthopedics proposed -> "yes" -> name -> "Tuesday morning" -> 3 offers -> "the second one" -> read-back -> "yes" -> confirmation; the row appears in `appointments.csv`.
4. CLI scenario 4: "What's your first available?" -> 3 soonest -> "Saturdays?" -> honest no, nearest offered -> "Tuesday or Thursday after 3" -> new offers -> "none of those" -> "Wednesday works" -> offers -> "the first" -> "yes" -> booked.
5. CLI scenario 5: "Do you have a female doctor who speaks Spanish?" -> filtered offers; her soonest slot is 4 days after the department's soonest -> the agent states both and asks -> "I'll wait for her" -> booked with her. Re-run answering "whoever is soonest" -> booked with the soonest doctor.
6. CLI: during an offer, "how long is the visit?" and "is there a cancel fee?" -> FAQ text word for word, then back to the offer.
7. Two sessions pick the same slot: the second gets `slot_taken` and a new offer in the same turn; one row in the CSV.
8. "chest pain" -> 911 line, call ends, no LLM call in the trace.
9. "One side of my face is drooping" -> the assistant ends the call with the 911 line; trace shows `end_call(emergency)`.
10. "I need a refill" -> another-team script, call ends.
11. "I feel off" -> Primary Care proposed -> "no" -> the 5 listed -> "none of those" -> "Connecting you with a human now", phase DEFERRED, trace reason `dept_unmatched`.
12. Voice (stretch): the §3.8 curl returns a playable `reply.wav`; in the browser, "chest pain" plays the committed 911 WAV with no TTS or LLM call in the trace; with `TTS_MODEL` set to a bad slug, the reply arrives as text and the trace shows `tts_failed`.
