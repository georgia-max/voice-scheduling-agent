"""Shared fixtures. Tests import the `booking` package from the repo root."""
import shutil
import sys
from pathlib import Path

import pytest
from pydantic_ai import models

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))

from booking.booking_agent import BookingAgent, memory_tools  # noqa: E402
from booking.db import read_appointments, read_doctors, read_schedule  # noqa: E402

# Unit tests never reach a real model. Live checks opt back in (tests/test_live.py).
models.ALLOW_MODEL_REQUESTS = False


def pytest_configure(config):
    config.addinivalue_line("markers", "live: calls the real model through OpenRouter (needs OPENROUTER_API_KEY)")


@pytest.fixture
def data_dir(tmp_path) -> Path:
    """A writable copy of data/, so tests never touch the real CSVs."""
    for f in DATA.iterdir():
        shutil.copy(f, tmp_path / f.name)
    return tmp_path


@pytest.fixture
def booking_tools():
    """In-memory booking tools loaded from the seed CSVs. Fresh per test."""
    return memory_tools(read_doctors(DATA / "doctors.csv"),
                        read_schedule(DATA / "schedule.csv"),
                        read_appointments(DATA / "appointments.csv"))


@pytest.fixture
def booking(booking_tools):
    return BookingAgent(booking_tools)


def pytest_report_header(config):
    return f"testing: {ROOT / 'booking'}"
