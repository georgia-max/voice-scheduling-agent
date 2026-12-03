from scripted import Script, call

from booking.booking_agent import BookingAgent, csv_tools
from booking.call import Phase
from booking.cli import main
from booking.db import read_appointments
from booking.faq import FAQ
from booking.guard import check
from booking.wiring import build_call, build_call_tools

CHEN_TUE_8 = "d05:2026-12-08T08:00:00"
CHEN_TUE_815 = "d05:2026-12-08T08:15:00"
CHEN_TUE_830 = "d05:2026-12-08T08:30:00"
SEARCH_TUE = call("find_slots", department="Orthopedics", windows=[{"day": "tue", "part": "morning"}])


class TestBuildCallTools:
    def test_wires_the_real_pieces(self, data_dir):
        booking, faq = BookingAgent(csv_tools(data_dir)), FAQ(data_dir / "faq.yaml")
        tools = build_call_tools(booking, faq, Script().model)
        assert tools.red_flag is check
        assert tools.book == booking.book
        assert tools.lookups.find_slots == booking.find_slots and tools.lookups.faq == faq.answer


class TestEndToEnd:
    def test_books_through_the_real_wiring(self, data_dir):
        script = Script(
            call("say", text="That sounds like Orthopedics. Shall I look for times there?"),
            call("say", text="What's your full name?"),
            call("say", text="What days and times work for you?"),
            SEARCH_TUE,
            call("offer", intro="Here are Tuesday mornings.", slot_ids=[CHEN_TUE_8, CHEN_TUE_815, CHEN_TUE_830]),
            call("propose_booking", slot_id=CHEN_TUE_815, patient_name="Jordan Lee"),
            call("confirm", answer="yes"),
        )
        events = []
        c = build_call(data_dir, script.model, "e2e", events.append)
        replies = [c.handle(t) for t in ["my knee hurts", "yes", "Jordan Lee", "Tuesday morning", "the second one", "yes"]]
        assert replies[3] == ("Here are Tuesday mornings. 1. Tue Dec 8, 8:00 AM with Dr. Emily Chen. "
                              "2. Tue Dec 8, 8:15 AM with Dr. Emily Chen. 3. Tue Dec 8, 8:30 AM with Dr. Emily Chen. "
                              "Which works for you?")
        assert replies[-1] == "You're booked: Tue Dec 8, 8:15 AM with Dr. Emily Chen. Your confirmation number is A0002. Goodbye."
        assert c.phase == Phase.BOOKED and script.responses == []
        appt = read_appointments(data_dir / "appointments.csv")[-1]
        assert (appt.doctor_id, appt.start.isoformat(), appt.patient, appt.key) == (
            "d05", "2026-12-08T08:15:00", "Jordan Lee", f"e2e:{CHEN_TUE_815}")
        assert any(e["event"] == "lookup" and e["tool"] == "find_slots" for e in events)

    def test_two_sessions_pick_the_same_slot(self, data_dir):
        a = build_call(data_dir, Script(SEARCH_TUE, call("propose_booking", slot_id=CHEN_TUE_8, patient_name="Ana Diaz"),
                                        call("confirm", answer="yes")).model, "a")
        b = build_call(data_dir, Script(SEARCH_TUE, call("propose_booking", slot_id=CHEN_TUE_8, patient_name="Sam Park"),
                                        call("confirm", answer="yes"),
                                        call("offer", intro="Sorry, that one was just taken.", slot_ids=[CHEN_TUE_830])).model, "b")
        a.handle("Tuesday at 8, Ana Diaz")
        b.handle("Tuesday at 8, Sam Park")
        a.handle("yes")
        assert b.handle("yes") == ("Sorry, that one was just taken. 1. Tue Dec 8, 8:30 AM with Dr. Emily Chen. "
                                   "Which works for you?")
        assert a.phase == Phase.BOOKED and b.phase == Phase.TALKING
        rows = [x for x in read_appointments(data_dir / "appointments.csv") if x.start.isoformat() == "2026-12-08T08:00:00"]
        assert [x.patient for x in rows] == ["Ana Diaz"]


class TestCli:
    def test_needs_a_key(self, monkeypatch, capsys):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        assert main([]) == 2
        assert "OPENROUTER_API_KEY" in capsys.readouterr().out
