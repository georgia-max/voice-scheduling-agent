from dataclasses import replace
from datetime import datetime

from booking.booking_agent import csv_tools, demo_now, memory_tools
from booking.db import Appointment, read_doctors, read_schedule, resolve

NEW = Appointment("A0002", "d01", datetime(2026, 12, 7, 8), datetime(2026, 12, 7, 8, 30), "Pat Doe", "k1")


class TestCsvReaders:
    def test_resolve_day_names_into_demo_weeks(self):
        assert resolve("tue", "09:00") == datetime(2026, 12, 8, 9)
        assert resolve("tue", "09:00", week=1) == datetime(2026, 12, 15, 9)

    def test_doctors_split_lists_and_state_facts(self, data_dir):
        doctors = {d.doctor_id: d for d in read_doctors(data_dir / "doctors.csv")}
        assert len(doctors) == 8
        assert doctors["d03"].languages == ("English", "Spanish")
        assert doctors["d05"].focus == ("knee", "sports injuries")
        assert doctors["d03"].facts() == "Dr. Maria Lopez, MD, speaks English and Spanish, focus: migraine, concussion"
        assert doctors["d02"].facts() == "James Okafor, NP, speaks English, focus: general, chronic conditions"

    def test_schedule_expands_two_weeks_and_keeps_blocked(self, data_dir):
        schedule = read_schedule(data_dir / "schedule.csv")
        assert schedule["d03"].working == [
            (datetime(2026, 12, 11, 9), datetime(2026, 12, 11, 15)),
            (datetime(2026, 12, 18, 9), datetime(2026, 12, 18, 15)),
        ]
        assert (datetime(2026, 12, 8, 12), datetime(2026, 12, 8, 13)) in schedule["d04"].booked


class TestCsvTools:
    def test_reads_the_seed(self, data_dir):
        tools = csv_tools(data_dir)
        assert len(tools.load_doctors()) == 8
        assert [a.appt_id for a in tools.load_appointments()] == ["A0001"]
        assert tools.now() == datetime(2026, 12, 7)

    def test_append_is_seen_by_a_second_instance(self, data_dir):
        writer, reader = csv_tools(data_dir), csv_tools(data_dir)
        writer.append_appointment(NEW)
        assert reader.load_appointments()[-1] == NEW


class TestMemoryTools:
    def test_matches_the_csv_tools(self, data_dir, booking_tools):
        disk = csv_tools(data_dir)
        assert booking_tools.load_doctors() == disk.load_doctors()
        assert booking_tools.load_schedule() == disk.load_schedule()
        assert booking_tools.load_appointments() == disk.load_appointments()

    def test_append_is_shared_by_every_holder(self, booking_tools):
        booking_tools.append_appointment(NEW)
        assert booking_tools.load_appointments()[-1] == NEW

    def test_seed_list_is_copied(self):
        seed = [NEW]
        tools = memory_tools([], {}, seed)
        tools.append_appointment(replace(NEW, appt_id="A0003", key="k2"))
        assert len(seed) == 1
        assert len(tools.load_appointments()) == 2

    def test_any_callable_fits_a_slot(self, booking_tools):
        later = replace(booking_tools, now=lambda: datetime(2026, 12, 9, 12))
        assert later.now() == datetime(2026, 12, 9, 12)
        assert booking_tools.now() == demo_now()
