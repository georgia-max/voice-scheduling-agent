"""Shared fixtures. Tests import the `booking` package from the repo root."""
import shutil
import sys
from pathlib import Path

import pytest
from pydantic_ai import models

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))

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


def pytest_report_header(config):
    return f"testing: {ROOT / 'booking'}"
