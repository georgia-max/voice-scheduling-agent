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
