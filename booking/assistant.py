"""The scheduling assistant: its tools, output validator, per-call context, and the Pydantic AI
Agent built on them.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Callable, Literal

import httpx
from pydantic import BaseModel
from pydantic_ai import Agent, ModelMessage, ModelRetry, RunContext, ToolOutput, UsageLimits
from pydantic_ai.capabilities import Caching
from pydantic_ai.exceptions import AgentRunError
from pydantic_ai.models import Model

from booking.booking_agent import DoctorFilter, OfferedSlot, Window
from booking.db import WEEK_START, Doctor
from booking.outputs import (AgentFailed, AssistantOutput, Day, Department, EndCall, FaqTopic, Offer,
                             Part, ProposeBooking, Say)

ADDRESS = "100 Hospital Way"
TRADEOFF = timedelta(days=2)
NOTE_WIDENED = "Nothing is open in that window. These are the nearest openings."
NOTE_NO_MORE = "No more openings in that window."
NOTE_NO_DOCTOR = "No doctor in {department} matches that preference."
NOTE_NONE = "Nothing is open in the next two weeks."
NOTE_TRADEOFF = ("The first opening with that preference is {preferred}; the soonest in {department} "
                 "is {soonest} [{soonest_id}]. Ask which the patient prefers.")


# ============================================================== Deps and state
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


# ============================================================== Tool argument and result models
class WindowArg(BaseModel):
    """A day and part of day the patient is free."""

    day: Day = "any"
    part: Part = "any"

    def to_window(self) -> Window:
        return Window(self.day, self.part)


class DoctorArg(BaseModel):
    """A preference about the doctor. Leave out whatever the patient did not ask for."""

    name: str | None = None
    gender: Literal["F", "M"] | None = None
    language: str | None = None
    role: Literal["MD", "NP"] | None = None

    def to_filter(self) -> DoctorFilter:
        return DoctorFilter(self.name, self.gender, self.language, self.role)


class SlotView(BaseModel):
    slot_id: str
    label: str


class SlotSearch(BaseModel):
    slots: list[SlotView]
    note: str | None = None


class DoctorFacts(BaseModel):
    name: str
    department: str
    role: str
    gender: str
    languages: list[str]
    focus: list[str]


# ============================================================== Tool adapters
def _traced(ctx: RunContext[AssistantDeps], tool: str, started: float) -> None:
    ctx.deps.trace({"event": "lookup", "session_id": ctx.deps.state.session_id, "tool": tool,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1)})


def find_slots(ctx: RunContext[AssistantDeps], department: Department, windows: list[WindowArg],
               doctor: DoctorArg | None = None, more: bool = False) -> SlotSearch:
    """Look up open appointment slots in a department, soonest first, at most 3 at a time.

    windows are the days and parts of day the patient can do; pass an empty list for "any time".
    doctor holds any preference about the doctor. Set more=True only when the patient asks for
    other times than the ones already offered. Offer only slot ids returned here.
    If note is set, follow it.
    """
    started = time.perf_counter()
    try:
        tools, state = ctx.deps.tools, ctx.deps.state
        skip = state.declined | (state.shown if more else set())
        flt = doctor.to_filter() if doctor else None
        wins = [w.to_window() for w in windows]

        def search(ws: list[Window]) -> list[OfferedSlot]:
            hits = tools.find_slots(department, ws, 3 + len(skip), flt)
            return [s for s in hits if s.slot_id not in skip][:3]

        found, note = search(wins), None
        if not found and wins and not more:
            found = search([])
            if found:
                note = NOTE_WIDENED
        if not found:
            if more:
                note = NOTE_NO_MORE
            elif flt and not tools.list_doctors(department, flt):
                note = NOTE_NO_DOCTOR.format(department=department)
            else:
                note = NOTE_NONE
        if flt and found and note is None:
            first = [s for s in tools.find_slots(department, wins, 1 + len(state.declined), None)
                     if s.slot_id not in state.declined][:1]
            if first and first[0].doctor.doctor_id != found[0].doctor.doctor_id \
                    and found[0].start - first[0].start > TRADEOFF:
                note = NOTE_TRADEOFF.format(preferred=found[0].label(), department=department,
                                            soonest=first[0].label(), soonest_id=first[0].slot_id)
                state.seen[first[0].slot_id] = first[0]
        for s in found:
            state.seen[s.slot_id] = s
        return SlotSearch(slots=[SlotView(slot_id=s.slot_id, label=s.label()) for s in found],
                          note=note)
    finally:
        _traced(ctx, "find_slots", started)


def list_doctors(ctx: RunContext[AssistantDeps], department: Department | None = None,
                 doctor: DoctorArg | None = None) -> list[DoctorFacts]:
    """List doctors with their role, gender, languages and focus areas, optionally for one
    department or matching a preference. Use it to answer questions about who a doctor is."""
    started = time.perf_counter()
    try:
        flt = doctor.to_filter() if doctor else None
        return [DoctorFacts(name=d.name, department=d.department, role=d.role, gender=d.gender,
                            languages=list(d.languages), focus=list(d.focus))
                for d in ctx.deps.tools.list_doctors(department, flt)]
    finally:
        _traced(ctx, "list_doctors", started)


def faq(ctx: RunContext[AssistantDeps], topic: FaqTopic, department: Department | None = None) -> str:
    """Get the approved answer to a general question. Say the returned text word for word.
    waitlist, urgency and np_pa need the department."""
    started = time.perf_counter()
    try:
        tools, state = ctx.deps.tools, ctx.deps.state
        if topic in ("waitlist", "urgency", "np_pa") and not department:
            raise ModelRetry(f"faq({topic}) needs the department.")
        values = {"address": ADDRESS, "dept": department or "", "soonest": "", "np": ""}
        if topic in ("waitlist", "urgency"):
            first = tools.soonest(department, None)
            values["soonest"] = first.label() if first else "after the next two weeks"
        elif topic == "np_pa":
            nps = tools.list_doctors(department, DoctorFilter(role="NP"))
            if nps:
                values["np"] = nps[0].name
                first = tools.soonest(department, DoctorFilter(name=nps[0].name))
                values["soonest"] = first.label() if first else "after the next two weeks"
            else:
                topic = "np_pa_none"
        text = tools.faq(topic, values)
        state.faq_said.append(text)
        return text
    finally:
        _traced(ctx, "faq", started)


# ============================================================== Output validator
def _check_slot(state: CallState, sid: str) -> None:
    if sid not in state.seen:
        raise ModelRetry(f"Unknown slot id {sid}. Offer only slot ids that find_slots returned in this call.")
    if sid in state.declined:
        raise ModelRetry(f"The patient declined {state.seen[sid].label()}. Do not offer it again.")


def check_output(ctx: RunContext[AssistantDeps], output: AssistantOutput) -> AssistantOutput:
    """Reject outputs that offer slots no lookup returned or skip a fetched FAQ answer."""
    state = ctx.deps.state
    if isinstance(output, EndCall):
        return output
    if isinstance(output, Offer):
        if not 1 <= len(output.slot_ids) <= 3:
            raise ModelRetry("Offer 1 to 3 slots.")
        if len(set(output.slot_ids)) != len(output.slot_ids):
            raise ModelRetry("Offer each slot once.")
        for sid in output.slot_ids:
            _check_slot(state, sid)
        spoken = output.intro
    elif isinstance(output, ProposeBooking):
        _check_slot(state, output.slot_id)
        if not output.patient_name.strip():
            raise ModelRetry("Ask for the patient's full name before proposing a booking.")
        return output
    else:
        assert isinstance(output, Say)
        spoken = output.text
    for text in state.faq_said:
        if text not in spoken:
            raise ModelRetry(f"Say the FAQ answer word for word: {text}")
    return output


# ============================================================== Call context
def call_context(ctx: RunContext[AssistantDeps]) -> str:
    """Facts about this call, rebuilt for every run."""
    state = ctx.deps.state
    d = WEEK_START
    lines = [f"Today is {d:%A, %B} {d.day}, {d.year}."]
    if state.offered:
        items = "; ".join(f"{i}. {state.seen[sid].label()} [{sid}]"
                          for i, sid in enumerate(state.offered, 1))
        lines.append(f"Current offer: {items}")
    else:
        lines.append("Current offer: none.")
    declined = [f"{state.seen[sid].label()} [{sid}]" for sid in sorted(state.declined) if sid in state.seen]
    if declined:
        lines.append("Declined at read-back (never offer again): " + "; ".join(declined))
    if state.patient:
        lines.append(f"Patient name: {state.patient}")
    if state.note:
        lines.append(f"Note: {state.note}")
    return "\n".join(lines)


# ============================================================== The agent
INSTRUCTIONS = """\
You are the scheduling line for one hospital. You book new appointments for the caller only.
Your replies are spoken aloud: one or two short sentences, plain words, no lists or formatting.
End every turn with exactly one output: say, offer, propose_booking or end_call.

Departments and example complaints:
- Primary Care: fever, cough or cold, general checkup, fatigue, feeling off.
- Neurology: headaches or migraines, dizziness, tingling hands, memory problems.
- Orthopedics: knee, back or joint pain, sprains, sports injuries.
- ENT: ear pain, sinus problems, sore throat, hearing loss.
- Cardiology: palpitations, high blood pressure, heart condition follow-up.

Flow:
1. Understand the complaint. Propose one department and get a yes. If the complaint is too vague to place, list the 5 departments instead.
2. If the patient says no, list the 5 departments. List them only once per call. If it is still unclear, end_call with dept_unmatched.
3. Ask for the patient's full name.
4. Ask which days and times work, and any doctor preference.
5. Call find_slots, then offer the slots it returned.
6. When the patient picks a slot from the current offer, propose_booking with that slot id and the full name.
Skip any step the patient has already answered.
Do not read the slot back or ask the patient to confirm it. The system does that after propose_booking.

Use end_call with the reason that fits:
- emergency: anything that sounds like an emergency.
- non_booking: a refill, billing, or anything else that is not a new appointment.
- someone_else: the appointment is for someone other than the caller.
- existing_appointment: cancelling, rescheduling or asking about an appointment they already have.
- never_mind: the patient no longer wants to book.
- dept_unmatched: no department fits after you listed the 5 once.

Doctors:
- Never rank or recommend doctors. To answer a question about a doctor, call list_doctors and read its facts.
- Pass any doctor preference to find_slots and keep it for later searches. Only "whoever is soonest" drops it.

Times:
- When find_slots returns a note, say it and let the patient choose.
- A new constraint replaces the old one: "actually Wednesday" means Wednesday only.
- Clock times become parts of day: morning is 8 to 12, afternoon 12 to 5, evening 5 to 8. Use every part that overlaps what the patient said.
- For "none of those" or "anything later?", call find_slots again with more=True.
- Slots are 30 minutes.
- The system reads the offered times after your intro, so keep the intro short and do not list times in it.
- Never state a time or doctor that a lookup did not return.

Side questions:
- Call faq and say its text word for word, then go back to booking.
- If the answer leads to slots, call find_slots and put the FAQ text word for word in the offer's intro.
- If no FAQ topic fits, say you don't have that information.

If the call context has a Note, act on it first.
"""

assistant = Agent(
    name="scheduling_assistant",
    deps_type=AssistantDeps,
    output_type=[ToolOutput(Say, name="say"), ToolOutput(Offer, name="offer"),
                 ToolOutput(ProposeBooking, name="propose_booking"), ToolOutput(EndCall, name="end_call")],
    instructions=INSTRUCTIONS,
    retries={"tools": 2, "output": 2},
    capabilities=[Caching()],
)
assistant.instructions(call_context)
assistant.tool(find_slots)
assistant.tool(list_doctors)
assistant.tool(faq)
assistant.output_validator(check_output)

Respond = Callable[[str, AssistantDeps, list[ModelMessage]], tuple[AssistantOutput, list[ModelMessage]]]


def run_assistant(model: Model | str, request_limit: int = 6) -> Respond:
    """Bind the assistant to a model. The returned function runs one patient turn."""

    def respond(text: str, deps: AssistantDeps,
                history: list[ModelMessage]) -> tuple[AssistantOutput, list[ModelMessage]]:
        deps.state.faq_said.clear()
        try:
            result = assistant.run_sync(text, deps=deps, message_history=history or None, model=model,
                                        usage_limits=UsageLimits(request_limit=request_limit))
        except (AgentRunError, httpx.HTTPError) as e:
            raise AgentFailed(type(e).__name__) from e
        deps.state.note = None
        return result.output, result.all_messages()

    return respond
