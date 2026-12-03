import json

import pytest

from booking.faq import FAQ, FAQ_TOPICS
from booking.guard import check
from booking.llm import DEFAULT_MODEL, model_name, require_key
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
        assert faq.answer("waitlist", {"soonest": "Tue Dec 8, 8:00 AM with Dr. Emily Chen"}) == (
            "I can't add you to a waitlist on this line. The soonest I have is Tue Dec 8, 8:00 AM with Dr. Emily Chen.")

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


class TestModelSetup:
    def test_default_is_a_sonnet_on_openrouter(self, monkeypatch):
        monkeypatch.delenv("BOOKING_MODEL", raising=False)
        assert model_name() == f"openrouter:{DEFAULT_MODEL}"
        assert DEFAULT_MODEL.startswith("anthropic/") and "sonnet" in DEFAULT_MODEL

    def test_model_comes_from_env(self, monkeypatch):
        monkeypatch.setenv("BOOKING_MODEL", "vendor/model-x")
        assert model_name() == "openrouter:vendor/model-x"

    def test_key_is_required(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
            require_key()

    def test_tests_never_reach_a_model(self):
        from pydantic_ai import models
        assert models.ALLOW_MODEL_REQUESTS is False
