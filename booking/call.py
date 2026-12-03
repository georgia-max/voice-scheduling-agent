"""The call controller: code, not an LLM. It owns the phases, runs the red-flag check first on
every turn, asks the scheduling assistant for each patient turn, and writes every fixed script,
offer and read-back itself.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

from pydantic_ai import ModelMessage

from booking.assistant import AssistantDeps, AssistantTools, CallState, Respond
from booking.booking_agent import BookResult, OfferedSlot, ToolTimeout
from booking.outputs import AgentFailed, Confirm, EndCall, Offer, ProposeBooking, Say

MSG_GREETING = "Hi, this is the scheduling line. What can I help you with today?"
MSG_ESCALATED = "This may be an emergency. Please hang up and call 911 now. Goodbye."
MSG_DEFER_NON_BOOKING = ("That's handled by another team, and I can only book new appointments. "
                         "I'll pass your request along. Goodbye.")
MSG_DEFER_CALLBACK = ("I wasn't able to find a slot that works today. "
                      "Our scheduling desk will call you back. Goodbye.")
MSG_DEFER_DEPT = "I wasn't able to match you to a department today. Connecting you with a human now."
MSG_GOODBYE = "No problem. Goodbye."
MSG_CLOSED = "This call has ended."
MSG_DIDNT_CATCH = "Sorry, I didn't catch that. Could you say it again?"
MSG_READ_BACK = "To confirm: {patient}, {label} in {department}, 30 minutes. Shall I book it?"
MSG_REASK = "Sorry, I need a yes or a no. Shall I book {label}?"
MSG_BOOKED = "You're booked: {label}. Your confirmation number is {appt_id}. Goodbye."
NOTE_TAKEN = "The slot {label} was just taken by another caller. Apologize briefly and offer other times."


class Phase(str, Enum):
    TALKING = "TALKING"
    CONFIRM_SLOT = "CONFIRM_SLOT"
    BOOKED = "BOOKED"
    DEFERRED = "DEFERRED"
    ESCALATED = "ESCALATED"


TERMINAL = {Phase.BOOKED, Phase.DEFERRED, Phase.ESCALATED}

END_SCRIPTS = {
    "emergency": MSG_ESCALATED,
    "non_booking": MSG_DEFER_NON_BOOKING,
    "someone_else": MSG_DEFER_NON_BOOKING,
    "existing_appointment": MSG_DEFER_NON_BOOKING,
    "never_mind": MSG_GOODBYE,
    "dept_unmatched": MSG_DEFER_DEPT,
}

OUTPUT_KINDS = {Say: "say", Offer: "offer", ProposeBooking: "propose_booking", EndCall: "end_call"}


# ============================================================== Tools
@dataclass
class CallTools:
    """Everything the controller calls. Any callable with these signatures works."""
    red_flag: Callable[[str], str | None]
    respond: Respond
    confirm: Callable[[str, str], Confirm]
    book: Callable[[str, str, str], BookResult]
    lookups: AssistantTools


# ============================================================== Fixed text
def render_offer(intro: str, slots: list[OfferedSlot]) -> str:
    items = " ".join(f"{i}. {slot.label()}." for i, slot in enumerate(slots, 1))
    return f"{intro} {items} Which works for you?"


def read_back(patient: str, slot: OfferedSlot) -> str:
    return MSG_READ_BACK.format(patient=patient, label=slot.label(), department=slot.doctor.department)


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


# ============================================================== Controller
class Call:
    """One phone call. `handle` takes the patient's words and returns the reply to speak."""

    def __init__(self, tools: CallTools, session_id: str, trace: Callable[[dict], None] | None = None, *,
                 max_turns: int = 14, max_book_attempts: int = 3):
        self.tools = tools
        self.session_id = session_id
        self.max_turns = max_turns
        self.max_book_attempts = max_book_attempts
        self._trace = trace or (lambda event: None)
        self.phase = Phase.TALKING
        self.turns = 0
        self.history: list[ModelMessage] = []
        self.failures = 0                       # assistant failures in a row
        self.state = CallState(session_id)
        self.deps = AssistantDeps(tools.lookups, self.state, self._trace)
        self.appt_id: str | None = None
        self.end_reason: str | None = None
        self._output_kind: str | None = None    # the assistant's output kind in the current turn

    def greeting(self) -> str:
        return MSG_GREETING

    def handle(self, text: str) -> str:
        if self.phase in TERMINAL:
            return MSG_CLOSED
        self.turns += 1
        started, phase_before, self._output_kind = time.perf_counter(), self.phase, None
        self._emit("turn", chars=len(text))
        try:
            return self._turn(text)
        finally:
            self._emit("turn_end", phase_before=phase_before.value, phase_after=self.phase.value,
                       output_kind=self._output_kind, latency_ms=_ms(started))

    def _turn(self, text: str) -> str:
        if self._call("red_flag", self.tools.red_flag, text) is not None:
            return self._end(Phase.ESCALATED, "red_flag", MSG_ESCALATED)
        if self.turns > self.max_turns:
            return self._end(Phase.DEFERRED, "turn_budget", MSG_DEFER_CALLBACK)
        if self.phase == Phase.CONFIRM_SLOT:
            return self._confirm(text)
        return self._talk(text)

    # ---------------------------------------------------------- TALKING
    def _talk(self, text: str) -> str:
        try:
            output, history = self._call("respond", self.tools.respond, text, self.deps, self.history)
        except AgentFailed as exc:
            self.failures += 1
            self._emit("error", tool="respond", error=str(exc), failures=self.failures)
            if self.failures >= 2:
                return self._end(Phase.DEFERRED, "agent_failed", MSG_DEFER_CALLBACK)
            return MSG_DIDNT_CATCH
        self.failures = 0
        self.history = history
        self._output_kind = OUTPUT_KINDS[type(output)]
        self._emit("output", kind=self._output_kind)
        state = self.state
        if isinstance(output, Say):
            return output.text
        if isinstance(output, Offer):
            state.offered = list(output.slot_ids)
            state.shown |= set(output.slot_ids)
            return render_offer(output.intro, [state.seen[sid] for sid in output.slot_ids])
        if isinstance(output, ProposeBooking):
            state.pending = state.seen[output.slot_id]
            state.patient = output.patient_name.strip()
            self._transition(Phase.CONFIRM_SLOT, "proposed")
            return read_back(state.patient, state.pending)
        phase = Phase.ESCALATED if output.reason == "emergency" else Phase.DEFERRED
        return self._end(phase, output.reason, END_SCRIPTS[output.reason])

    # ---------------------------------------------------------- CONFIRM_SLOT
    def _confirm(self, text: str) -> str:
        slot = self.state.pending
        try:
            answer = self._call("confirm", self.tools.confirm, text, read_back(self.state.patient, slot)).answer
        except AgentFailed as exc:
            self._emit("error", tool="confirm", error=str(exc))
            answer = "unclear"
        self._emit("confirm", answer=answer)
        if answer == "yes":
            return self._book(text)
        if answer == "no":
            self._decline(slot)
            self._transition(Phase.TALKING, "declined")
            return self._talk(text)
        return MSG_REASK.format(label=slot.label())

    def _book(self, text: str) -> str:
        slot = self.state.pending
        key = f"{self.session_id}:{slot.slot_id}"
        for attempt in range(1, self.max_book_attempts + 1):
            if attempt > 1:
                self._emit("retry", tool="book", attempt=attempt)
            try:
                result = self._call("book", self.tools.book, slot.slot_id, key, self.state.patient)
            except ToolTimeout:
                continue
            if result.status == "booked":
                self.appt_id = result.appt_id
                return self._end(Phase.BOOKED, "booked",
                                 MSG_BOOKED.format(label=slot.label(), appt_id=result.appt_id))
            if result.status == "slot_taken":
                self._decline(slot)
                self.state.offered = []   # its neighbours may overlap the new booking: look up again
                self.state.note = NOTE_TAKEN.format(label=slot.label())
                self._transition(Phase.TALKING, "slot_taken")
                return self._talk(text)
            # unknown_slot (or any status this controller does not know): an internal bug, never booked
            self._emit("error", tool="book", status=result.status)
            return self._end(Phase.DEFERRED, "unknown_slot", MSG_DEFER_CALLBACK)
        # every attempt timed out; the key lets the desk find a booking that committed anyway
        self._emit("error", tool="book", status="timeout", attempts=self.max_book_attempts)
        return self._end(Phase.DEFERRED, "book_failed", MSG_DEFER_CALLBACK)

    def _decline(self, slot: OfferedSlot) -> None:
        """The slot is never offered again: declined at read-back or taken by another caller."""
        self.state.declined.add(slot.slot_id)
        self.state.offered = [sid for sid in self.state.offered if sid != slot.slot_id]
        self.state.pending = None

    # ---------------------------------------------------------- Helpers
    def _emit(self, event: str, **fields: Any) -> None:
        self._trace({"session_id": self.session_id, "phase": self.phase.value, "turn": self.turns,
                     "event": event, **fields})

    def _call(self, name: str, fn: Callable[..., Any], *args: Any) -> Any:
        started = time.perf_counter()
        try:
            result = fn(*args)
        except Exception as exc:
            self._emit("tool_call", tool=name, ok=False, latency_ms=_ms(started), error=type(exc).__name__)
            raise
        self._emit("tool_call", tool=name, ok=True, latency_ms=_ms(started))
        return result

    def _transition(self, phase: Phase, reason: str) -> None:
        """The event's `phase` is the phase being left; `to` is the new one."""
        self._emit("transition", to=phase.value, reason=reason)
        self.phase = phase

    def _end(self, phase: Phase, reason: str, script: str) -> str:
        self.end_reason = reason
        self._transition(phase, reason)
        return script
