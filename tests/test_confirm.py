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
