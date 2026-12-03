"""The CSV store: doctors, weekly schedule and appointments."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from booking.slots import Provider

DEPARTMENTS = ("Primary Care", "Neurology", "Orthopedics", "ENT", "Cardiology")
DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
WEEK_START = date(2026, 12, 7)  # a Monday
HORIZON_WEEKS = 2

APPOINTMENT_FIELDS = ("appt_id", "doctor_id", "start", "end", "patient", "key")


@dataclass(frozen=True)
class Doctor:
    doctor_id: str
    name: str
    department: str
    role: str
    gender: str
    languages: tuple[str, ...]
    focus: tuple[str, ...]

    def facts(self) -> str:
        """One sentence of facts the assistant may repeat to the patient."""
        return (f"{self.name}, {self.role}, speaks {' and '.join(self.languages)}, "
                f"focus: {', '.join(self.focus)}")


@dataclass(frozen=True)
class Appointment:
    appt_id: str
    doctor_id: str
    start: datetime
    end: datetime
    patient: str
    key: str


def resolve(day: str, hhmm: str, week: int = 0) -> datetime:
    """Turn a weekday name and HH:MM into a datetime in the demo horizon."""
    d = WEEK_START + timedelta(weeks=week, days=DAYS.index(day))
    hour, minute = hhmm.split(":")
    return datetime(d.year, d.month, d.day, int(hour), int(minute))


def _split(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(";") if part.strip())


def _rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_doctors(path: Path) -> list[Doctor]:
    return [Doctor(r["doctor_id"], r["name"], r["department"], r["role"], r["gender"],
                   _split(r["languages"]), _split(r["focus"]))
            for r in _rows(path)]


def read_schedule(path: Path) -> dict[str, Provider]:
    """Expand each weekly row to every week of the horizon; `blocked` rows become booked spans."""
    providers: dict[str, Provider] = {}
    for r in _rows(path):
        provider = providers.setdefault(r["doctor_id"], Provider(r["doctor_id"], []))
        target = provider.booked if r["type"] == "blocked" else provider.working
        for week in range(HORIZON_WEEKS):
            target.append((resolve(r["day"], r["start"], week), resolve(r["day"], r["end"], week)))
    for provider in providers.values():
        provider.working.sort()
        provider.booked.sort()
    return providers


def read_appointments(path: Path) -> list[Appointment]:
    return [Appointment(r["appt_id"], r["doctor_id"], datetime.fromisoformat(r["start"]),
                        datetime.fromisoformat(r["end"]), r["patient"], r["key"])
            for r in _rows(path)]


def write_appointment(path: Path, appt: Appointment) -> None:
    """Append one row."""
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerow(
            [appt.appt_id, appt.doctor_id, appt.start.isoformat(), appt.end.isoformat(),
             appt.patient, appt.key])
