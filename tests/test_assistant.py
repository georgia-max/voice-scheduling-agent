from typing import get_args

import pytest
from pydantic_ai.exceptions import UsageLimitExceeded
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
        with pytest.raises(AgentFailed) as exc:
            run_assistant(script.model)("who works there?", make_deps(booking, data_dir), [])
        assert len(script.requests) == 6
        assert isinstance(exc.value.__cause__, UsageLimitExceeded)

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
