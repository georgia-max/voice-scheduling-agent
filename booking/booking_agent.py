"""The booking agent: a deterministic code agent over swappable tools."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable

from booking.db import (DAYS, HORIZON_WEEKS, Appointment, Doctor, read_appointments,
                        read_doctors, read_schedule, resolve, write_appointment)
from booking.slots import Provider, Span, find_slots, intersect, subtract

PARTS = {"morning": ("08:00", "12:00"), "afternoon": ("12:00", "17:00"),
         "evening": ("17:00", "20:00"), "any": ("00:00", "23:59")}


# ============================================================== Value types
@dataclass(frozen=True)
class Window:
    day: str    # one of DAYS, or "any"
    part: str   # one of PARTS


@dataclass(frozen=True)
class DoctorFilter:
    name: str | None = None
    gender: str | None = None
    language: str | None = None
    role: str | None = None

    def matches(self, d: Doctor) -> bool:
        return ((self.name is None or self.name.lower() in d.name.lower())
                and (self.gender is None or self.gender.lower() == d.gender.lower())
                and (self.language is None or self.language.lower() in (l.lower() for l in d.languages))
                and (self.role is None or self.role.lower() == d.role.lower()))


@dataclass(frozen=True)
class OfferedSlot:
    slot_id: str
    doctor: Doctor
    start: datetime
    end: datetime

    def time_label(self) -> str:
        return f"{self.start.hour % 12 or 12}:{self.start.minute:02d}"

    def label(self) -> str:
        s = self.start
        return (f"{s:%a %b} {s.day}, {self.time_label()} {'AM' if s.hour < 12 else 'PM'} "
                f"with {self.doctor.name}")


@dataclass(frozen=True)
class BookResult:
    status: str            # "booked" | "slot_taken" | "unknown_slot"
    appt_id: str | None


class ToolTimeout(Exception):
    """A tool call timed out; its side effect may or may not have happened."""


# ====================================================================== Tools
@dataclass
class BookingTools:
    """Everything the booking agent can do to the outside world."""
    load_doctors: Callable[[], list[Doctor]]
    load_schedule: Callable[[], dict[str, Provider]]   # doctor_id -> working + blocked spans over the horizon
    load_appointments: Callable[[], list[Appointment]]  # called fresh before every search and every write
    append_appointment: Callable[[Appointment], None]
    now: Callable[[], datetime]                        # earliest bookable moment


def demo_now() -> datetime:
    return datetime(2026, 12, 7)


def csv_tools(data_dir: Path, now: Callable[[], datetime] = demo_now) -> BookingTools:
    """Read the CSVs on every call; append to appointments.csv."""
    data_dir = Path(data_dir)
    return BookingTools(
        load_doctors=lambda: read_doctors(data_dir / "doctors.csv"),
        load_schedule=lambda: read_schedule(data_dir / "schedule.csv"),
        load_appointments=lambda: read_appointments(data_dir / "appointments.csv"),
        append_appointment=lambda appt: write_appointment(data_dir / "appointments.csv", appt),
        now=now,
    )


def memory_tools(doctors: list[Doctor], schedule: dict[str, Provider],
                 appointments: Iterable[Appointment] = (),
                 now: Callable[[], datetime] = demo_now) -> BookingTools:
    """In-memory tools. Every agent holding this instance sees every append."""
    stored = list(appointments)
    return BookingTools(
        load_doctors=lambda: list(doctors),
        load_schedule=lambda: schedule,
        load_appointments=lambda: list(stored),
        append_appointment=stored.append,
        now=now,
    )


# ====================================================================== Agent
class BookingAgent:
    """Finds open slots and writes bookings. No LLM, no state beyond its tools."""

    def __init__(self, tools: BookingTools, slot_min: int = 30, step_min: int = 15):
        self.tools = tools
        self.slot_min = slot_min
        self.step_min = step_min

    def list_doctors(self, department: str | None = None,
                     doctor_filter: DoctorFilter | None = None) -> list[Doctor]:
        flt = doctor_filter or DoctorFilter()
        return [d for d in self.tools.load_doctors()
                if (department is None or d.department == department) and flt.matches(d)]

    def find_slots(self, department: str, windows: list[Window], n: int,
                   doctor_filter: DoctorFilter | None = None) -> list[OfferedSlot]:
        doctors = {d.doctor_id: d for d in self.list_doctors(department, doctor_filter)}
        schedule = self.tools.load_schedule()
        appts = self.tools.load_appointments()
        spans = _window_spans(windows)
        providers = []
        for doctor_id in doctors:
            sched = schedule.get(doctor_id)
            if sched is None:
                continue
            working = sched.working if spans is None else intersect(sched.working, spans)
            busy = list(sched.booked) + [(a.start, a.end) for a in appts if a.doctor_id == doctor_id]
            providers.append(Provider(doctor_id, working, busy))
        found = find_slots(providers, self.slot_min, n, self.tools.now(), self.step_min)
        return [OfferedSlot(f"{s.provider_id}:{s.start.isoformat()}", doctors[s.provider_id],
                            s.start, s.end) for s in found]

    def soonest(self, department: str,
                doctor_filter: DoctorFilter | None = None) -> OfferedSlot | None:
        found = self.find_slots(department, [], 1, doctor_filter)
        return found[0] if found else None

    def book(self, slot_id: str, idempotency_key: str, patient: str) -> BookResult:
        unknown = BookResult("unknown_slot", None)
        try:
            doctor_id, start_text = slot_id.split(":", 1)
            start = datetime.fromisoformat(start_text)
        except ValueError:
            return unknown
        if doctor_id not in {d.doctor_id for d in self.tools.load_doctors()}:
            return unknown
        appts = self.tools.load_appointments()
        for a in appts:
            if a.key == idempotency_key:
                return BookResult("booked", a.appt_id)
        sched = self.tools.load_schedule().get(doctor_id)
        end = start + timedelta(minutes=self.slot_min)
        if sched is None or (start.hour * 60 + start.minute) % self.step_min or start.second or start.microsecond:
            return unknown
        if not any(s <= start and end <= e for s, e in subtract(sched.working, sched.booked)):
            return unknown
        if any(a.doctor_id == doctor_id and a.start < end and start < a.end for a in appts):
            return BookResult("slot_taken", None)
        appt_id = f"A{len(appts) + 1:04d}"
        self.tools.append_appointment(Appointment(appt_id, doctor_id, start, end, patient, idempotency_key))
        return BookResult("booked", appt_id)


def _window_spans(windows: list[Window]) -> list[Span] | None:
    """Concrete spans over the horizon; None means no restriction."""
    if not windows:
        return None
    spans: list[Span] = []
    for w in windows:
        part_start, part_end = PARTS[w.part]
        days = DAYS if w.day == "any" else (w.day,)
        for week in range(HORIZON_WEEKS):
            for day in days:
                spans.append((resolve(day, part_start, week), resolve(day, part_end, week)))
    return spans
