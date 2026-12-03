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

    def test_declined_slot_leaves_the_current_offer(self, booking):
        call = make_call(booking, [Offer(intro="Here are Tuesday mornings.", slot_ids=[CHEN_TUE_8, CHEN_TUE_815]),
                                   PROPOSE_CHEN_8, Say(text="Would 8:15 work instead?")], ["no"])
        call.handle("Tuesday morning")
        call.handle("the first one")
        call.handle("no")
        assert call.state.offered == [CHEN_TUE_815]


class TestBookingFailures:
    def test_slot_taken_reoffers_in_the_same_turn(self, booking):
        call = make_call(booking, [PROPOSE_CHEN_8, Offer(intro="Sorry, that one was just taken.", slot_ids=[CHEN_TUE_830])],
                         ["yes"])
        call.handle("the first one")
        booking.book(CHEN_TUE_8, "other:1", "Someone Else")   # another caller takes it during the read-back
        assert call.handle("yes") == (
            "Sorry, that one was just taken. 1. Tue Dec 8, 8:30 AM with Dr. Emily Chen. Which works for you?")
        assert call.phase == Phase.TALKING and CHEN_TUE_8 in call.state.declined
        assert call.tools.respond.notes[-1] == (
            f"The slot {CHEN_8_LABEL} was just taken by another caller. Apologize briefly and offer other times.")

    def test_slot_taken_clears_the_current_offer(self, booking):
        call = make_call(booking, [Offer(intro="Here are Tuesday mornings.", slot_ids=[CHEN_TUE_8, CHEN_TUE_815, CHEN_TUE_830]),
                                   PROPOSE_CHEN_8, Say(text="Sorry, that one was just taken. Let me look again.")],
                         ["yes"])
        call.handle("Tuesday morning")
        call.handle("the first one")
        booking.book(CHEN_TUE_8, "other:1", "Someone Else")   # 8:15 now overlaps the other caller's 8:00-8:30
        call.handle("yes")
        assert call.state.offered == []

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

    def test_turn_end_records_phases_and_output_kind(self, booking):
        events = []
        call = make_call(booking, [PROPOSE_CHEN_8], ["yes"], events=events)
        call.handle("the first one")
        call.handle("yes")
        ends = [e for e in events if e["event"] == "turn_end"]
        assert [(e["turn"], e["phase_before"], e["phase_after"], e["output_kind"]) for e in ends] == [
            (1, "TALKING", "CONFIRM_SLOT", "propose_booking"), (2, "CONFIRM_SLOT", "BOOKED", None)]
        assert all("latency_ms" in e for e in ends)

    def test_no_trace_is_a_no_op_for_the_lookups(self, booking):
        call = make_call(booking)
        assert call.deps.trace({"event": "lookup"}) is None
