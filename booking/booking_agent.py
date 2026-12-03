"""The booking agent: a deterministic code agent over swappable tools."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

from booking.db import (Appointment, Doctor, read_appointments, read_doctors,
                        read_schedule, write_appointment)
from booking.slots import Provider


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
