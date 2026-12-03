from dataclasses import replace
from datetime import datetime

import pytest

from booking.booking_agent import BookingAgent, BookResult, DoctorFilter, Window, csv_tools


def dt(day, h, m=0):
    return datetime(2026, 12, day, h, m)


def ids(doctors):
    return [d.doctor_id for d in doctors]


def starts(slots):
    return [s.start for s in slots]


class TestListDoctors:
    @pytest.mark.parametrize("department, flt, expected", [
        ("Neurology", None, ["d03", "d04"]),
        ("Neurology", DoctorFilter(gender="f"), ["d03"]),
        ("Neurology", DoctorFilter(language="spanish"), ["d03"]),
        ("Primary Care", DoctorFilter(role="np"), ["d02"]),
        ("Orthopedics", DoctorFilter(name="patel"), []),
        (None, DoctorFilter(name="patel"), ["d04"]),
    ])
    def test_filters(self, booking, department, flt, expected):
        assert ids(booking.list_doctors(department, flt)) == expected


class TestFindSlots:
    def test_tuesday_morning_orthopedics(self, booking):
        slots = booking.find_slots("Orthopedics", [Window("tue", "morning")], 3)
        assert starts(slots) == [dt(8, 8), dt(8, 8, 15), dt(8, 8, 30)]
        assert ids(s.doctor for s in slots) == ["d05", "d05", "d05"]
        assert slots[0].slot_id == "d05:2026-12-08T08:00:00"
        assert slots[0].label() == "Tue Dec 8, 8:00 AM with Dr. Emily Chen"
        assert slots[1].time_label() == "8:15"

    def test_skips_existing_appointment(self, booking):
        found = starts(booking.find_slots("Orthopedics", [Window("tue", "morning")], 50))
        assert dt(8, 8, 45) not in found and dt(8, 9) not in found and dt(8, 9, 15) not in found
        assert dt(8, 9, 30) in found

    def test_no_window_means_any_time(self, booking):
        assert starts(booking.find_slots("Neurology", [], 1)) == [dt(7, 8)]

    def test_several_windows_across_both_weeks(self, booking):
        slots = booking.find_slots("Cardiology", [Window("tue", "morning"), Window("thu", "morning")], 100)
        assert {s.start.day for s in slots} == {8, 10, 15, 17}

    @pytest.mark.parametrize("window", [Window("sat", "any"), Window("any", "evening")])
    def test_honest_empty(self, booking, window):
        assert booking.find_slots("Neurology", [window], 3) == []

    def test_doctor_filter(self, booking):
        slots = booking.find_slots("Neurology", [], 3, DoctorFilter(gender="F"))
        assert starts(slots) == [dt(11, 9), dt(11, 9, 15), dt(11, 9, 30)]


class TestSoonest:
    def test_department_and_filtered(self, booking):
        assert booking.soonest("Neurology").start == dt(7, 8)
        assert booking.soonest("Neurology", DoctorFilter(gender="F")).start == dt(11, 9)

    def test_none_when_nobody_matches(self, booking):
        assert booking.soonest("Orthopedics", DoctorFilter(name="haddad")) is None


class TestBook:
    def test_books_once_and_is_idempotent(self, booking, booking_tools):
        slot = booking.find_slots("Neurology", [], 1)[0]
        first = booking.book(slot.slot_id, "sess:1", "Pat Doe")
        again = booking.book(slot.slot_id, "sess:1", "Pat Doe")
        assert first == again == BookResult("booked", "A0002")
        assert len(booking_tools.load_appointments()) == 2

    def test_other_key_gets_slot_taken(self, booking):
        slot = booking.find_slots("Neurology", [], 1)[0]
        booking.book(slot.slot_id, "a", "Pat")
        assert booking.book(slot.slot_id, "b", "Sam") == BookResult("slot_taken", None)

    def test_booked_slot_is_no_longer_offered(self, booking):
        slot = booking.find_slots("Neurology", [], 1)[0]
        booking.book(slot.slot_id, "a", "Pat")
        assert slot.slot_id not in [s.slot_id for s in booking.find_slots("Neurology", [], 5)]

    @pytest.mark.parametrize("slot_id", [
        "garbage",
        "d99:2026-12-07T08:00:00",   # unknown doctor
        "d04:2026-12-07T03:00:00",   # outside working hours
        "d04:2026-12-07T08:07:00",   # off the 15-minute grid
        "d04:2026-12-08T12:00:00",   # blocked
    ])
    def test_unknown_slot_never_raises(self, booking, slot_id):
        assert booking.book(slot_id, "k", "Pat").status == "unknown_slot"


class TestSwapTools:
    def test_two_agents_sharing_memory_tools_cannot_double_book(self, booking_tools):
        a, b = BookingAgent(booking_tools), BookingAgent(booking_tools)
        slot = a.find_slots("ENT", [], 1)[0]
        assert b.book(slot.slot_id, "b", "Sam").status == "booked"
        assert a.book(slot.slot_id, "a", "Pat").status == "slot_taken"

    def test_two_agents_on_one_csv_cannot_double_book(self, data_dir):
        a, b = BookingAgent(csv_tools(data_dir)), BookingAgent(csv_tools(data_dir))
        slot = a.find_slots("ENT", [], 1)[0]
        assert b.book(slot.slot_id, "b", "Sam").status == "booked"
        assert a.book(slot.slot_id, "a", "Pat").status == "slot_taken"

    def test_now_sets_the_earliest_slot(self, booking_tools):
        agent = BookingAgent(replace(booking_tools, now=lambda: dt(9, 12)))
        assert agent.soonest("Neurology").start == dt(9, 12)

    def test_appointments_are_read_fresh_on_every_search(self, booking_tools):
        reads = []
        counting = replace(booking_tools,
                           load_appointments=lambda: reads.append(1) or booking_tools.load_appointments())
        agent = BookingAgent(counting)
        agent.find_slots("ENT", [], 1)
        agent.find_slots("ENT", [], 1)
        assert len(reads) == 2
