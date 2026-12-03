from types import SimpleNamespace

import pytest
from pydantic_ai import ModelRetry

from booking.assistant import (AssistantDeps, AssistantTools, CallState, DoctorArg, WindowArg,
                               call_context, check_output, faq, find_slots, list_doctors)
from booking.faq import FAQ
from booking.outputs import EndCall, Offer, ProposeBooking, Say

CHEN_TUE_8 = "d05:2026-12-08T08:00:00"
CHEN_TUE_815 = "d05:2026-12-08T08:15:00"
CHEN_TUE_830 = "d05:2026-12-08T08:30:00"
PATEL_MON_8 = "d04:2026-12-07T08:00:00"
LOPEZ_FRI_9 = "d03:2026-12-11T09:00:00"
TUE_MORNING = [WindowArg(day="tue", part="morning")]


def make_ctx(booking, data_dir, events=None, **state):
    tools = AssistantTools(booking.find_slots, booking.soonest, booking.list_doctors,
                           FAQ(data_dir / "faq.yaml").answer)
    trace = events.append if events is not None else (lambda e: None)
    return SimpleNamespace(deps=AssistantDeps(tools, CallState("sess1", **state), trace))


def ids(search):
    return [s.slot_id for s in search.slots]


class TestFindSlotsTool:
    def test_returns_three_and_records_them(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        result = find_slots(ctx, "Orthopedics", TUE_MORNING)
        assert ids(result) == [CHEN_TUE_8, CHEN_TUE_815, CHEN_TUE_830]
        assert result.slots[0].label == "Tue Dec 8, 8:00 AM with Dr. Emily Chen"
        assert result.note is None
        assert set(ctx.deps.state.seen) == {CHEN_TUE_8, CHEN_TUE_815, CHEN_TUE_830}

    def test_never_returns_a_declined_slot(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir, declined={CHEN_TUE_8})
        assert ids(find_slots(ctx, "Orthopedics", TUE_MORNING)) == [
            CHEN_TUE_815, CHEN_TUE_830, "d05:2026-12-08T09:30:00"]   # 9:00 is the seed booking

    def test_more_skips_slots_already_shown(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir, shown={CHEN_TUE_8, CHEN_TUE_815, CHEN_TUE_830})
        assert ids(find_slots(ctx, "Orthopedics", TUE_MORNING, more=True)) == [
            "d05:2026-12-08T09:30:00", "d05:2026-12-08T09:45:00", "d05:2026-12-08T10:00:00"]

    def test_more_when_nothing_is_left(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        result = find_slots(ctx, "Neurology", [WindowArg(day="fri", part="evening")], more=True)
        assert result.slots == []
        assert result.note == "No more openings in that window."

    def test_empty_window_widens_with_a_note(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        result = find_slots(ctx, "Orthopedics", [WindowArg(day="sat")])
        assert result.note == "Nothing is open in that window. These are the nearest openings."
        assert ids(result) == ["d05:2026-12-07T08:00:00", "d05:2026-12-07T08:15:00", "d05:2026-12-07T08:30:00"]

    def test_tradeoff_note_when_the_preferred_doctor_is_later(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        result = find_slots(ctx, "Neurology", [], DoctorArg(gender="F", language="Spanish"))
        assert ids(result)[0] == LOPEZ_FRI_9
        assert result.note == (
            "The first opening with that preference is Fri Dec 11, 9:00 AM with Dr. Maria Lopez; "
            f"the soonest in Neurology is Mon Dec 7, 8:00 AM with Dr. Anil Patel [{PATEL_MON_8}]. "
            "Ask which the patient prefers.")
        assert PATEL_MON_8 in ctx.deps.state.seen

    def test_tradeoff_note_skips_a_declined_soonest_slot(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir, declined={PATEL_MON_8})
        result = find_slots(ctx, "Neurology", [], DoctorArg(gender="F", language="Spanish"))
        assert PATEL_MON_8 not in result.note
        assert PATEL_MON_8 not in ctx.deps.state.seen
        assert "the soonest in Neurology is Mon Dec 7, 8:15 AM with Dr. Anil Patel" in result.note

    def test_no_tradeoff_note_when_the_preferred_doctor_is_soonest(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        assert find_slots(ctx, "Neurology", [], DoctorArg(name="Patel")).note is None

    def test_nobody_matches_the_preference(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        result = find_slots(ctx, "Neurology", [], DoctorArg(language="French"))
        assert result.slots == []
        assert result.note == "No doctor in Neurology matches that preference."

    def test_each_lookup_is_traced(self, booking, data_dir):
        events = []
        find_slots(make_ctx(booking, data_dir, events), "Orthopedics", TUE_MORNING)
        assert [(e["event"], e["tool"]) for e in events] == [("lookup", "find_slots")]
        assert events[0]["session_id"] == "sess1" and "latency_ms" in events[0]


class TestOtherTools:
    def test_list_doctors_reads_facts(self, booking, data_dir):
        doctors = list_doctors(make_ctx(booking, data_dir), "Neurology")
        assert [d.name for d in doctors] == ["Dr. Maria Lopez", "Dr. Anil Patel"]
        lopez = doctors[0]
        assert (lopez.department, lopez.role, lopez.gender) == ("Neurology", "MD", "F")
        assert lopez.languages == ["English", "Spanish"] and lopez.focus == ["migraine", "concussion"]

    def test_faq_text_is_recorded(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        assert faq(ctx, "visit_length") == "Appointments are 30 minutes."
        assert ctx.deps.state.faq_said == ["Appointments are 30 minutes."]

    def test_faq_fills_the_department_soonest(self, booking, data_dir):
        assert faq(make_ctx(booking, data_dir), "urgency", "Orthopedics") == (
            "If you feel this is an emergency, please call 911. I can't give medical advice. "
            "The soonest I have in Orthopedics is Mon Dec 7, 8:00 AM with Dr. Emily Chen.")

    def test_faq_nurse_practitioner(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        assert faq(ctx, "np_pa", "Primary Care") == (
            "Yes, James Okafor is a nurse practitioner in Primary Care. "
            "Their soonest opening is Mon Dec 7, 8:00 AM with James Okafor.")
        assert faq(ctx, "np_pa", "ENT") == "We don't have a nurse practitioner in ENT."

    def test_faq_that_needs_a_department_asks_for_it(self, booking, data_dir):
        with pytest.raises(ModelRetry):
            faq(make_ctx(booking, data_dir), "waitlist")


class TestCheckOutput:
    @pytest.fixture
    def ctx(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        find_slots(ctx, "Orthopedics", TUE_MORNING)
        return ctx

    def test_valid_offer_passes(self, ctx):
        offer = Offer(intro="Here are Tuesday mornings.", slot_ids=[CHEN_TUE_8, CHEN_TUE_815])
        assert check_output(ctx, offer) is offer

    @pytest.mark.parametrize("slot_ids", [
        [],
        [CHEN_TUE_8, CHEN_TUE_8],
        ["d99:2026-12-08T08:00:00"],
        [CHEN_TUE_8, CHEN_TUE_815, CHEN_TUE_830, PATEL_MON_8],
    ])
    def test_bad_offer_shapes_are_retried(self, ctx, slot_ids):
        with pytest.raises(ModelRetry):
            check_output(ctx, Offer(intro="Here.", slot_ids=slot_ids))

    def test_declined_slot_is_rejected(self, ctx):
        ctx.deps.state.declined.add(CHEN_TUE_8)
        with pytest.raises(ModelRetry):
            check_output(ctx, Offer(intro="Here.", slot_ids=[CHEN_TUE_8]))
        with pytest.raises(ModelRetry):
            check_output(ctx, ProposeBooking(slot_id=CHEN_TUE_8, patient_name="Jordan Lee"))

    def test_proposal_needs_a_seen_slot_and_a_name(self, ctx):
        with pytest.raises(ModelRetry):
            check_output(ctx, ProposeBooking(slot_id="d99:2026-12-08T08:00:00", patient_name="Jordan Lee"))
        with pytest.raises(ModelRetry):
            check_output(ctx, ProposeBooking(slot_id=CHEN_TUE_8, patient_name="  "))
        ok = ProposeBooking(slot_id=CHEN_TUE_8, patient_name="Jordan Lee")
        assert check_output(ctx, ok) is ok

    def test_faq_text_must_be_said_word_for_word(self, ctx):
        faq(ctx, "cancel_policy")
        with pytest.raises(ModelRetry):
            check_output(ctx, Say(text="No fee if you cancel a day ahead."))
        say = Say(text="No fee with 24 hours' notice. Anything else?")
        assert check_output(ctx, say) is say
        offer = Offer(intro="No fee with 24 hours' notice. Here are times.", slot_ids=[CHEN_TUE_8])
        assert check_output(ctx, offer) is offer

    def test_end_call_always_passes(self, ctx):
        faq(ctx, "visit_length")
        end = EndCall(reason="emergency")
        assert check_output(ctx, end) is end


class TestCallContext:
    def test_empty_call(self, booking, data_dir):
        assert call_context(make_ctx(booking, data_dir)) == (
            "Today is Monday, December 7, 2026.\nCurrent offer: none.")

    def test_lists_offer_declined_name_and_note(self, booking, data_dir):
        ctx = make_ctx(booking, data_dir)
        find_slots(ctx, "Orthopedics", TUE_MORNING)
        state = ctx.deps.state
        state.offered, state.declined = [CHEN_TUE_8], {CHEN_TUE_815}
        state.patient, state.note = "Jordan Lee", "Slot taken."
        assert call_context(ctx).splitlines() == [
            "Today is Monday, December 7, 2026.",
            f"Current offer: 1. Tue Dec 8, 8:00 AM with Dr. Emily Chen [{CHEN_TUE_8}]",
            f"Declined at read-back (never offer again): Tue Dec 8, 8:15 AM with Dr. Emily Chen [{CHEN_TUE_815}]",
            "Patient name: Jordan Lee",
            "Note: Slot taken.",
        ]
