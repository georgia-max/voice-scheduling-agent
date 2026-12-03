from pathlib import Path

REAL_DATA = Path(__file__).resolve().parent.parent / "data"
SEED_FILES = ["appointments.csv", "doctors.csv", "faq.yaml", "schedule.csv"]


def test_data_dir_is_an_isolated_copy_of_seed_data(data_dir):
    assert data_dir.resolve() != REAL_DATA.resolve()
    assert sorted(p.name for p in data_dir.iterdir()) == SEED_FILES
    for name in SEED_FILES:
        assert (data_dir / name).read_bytes() == (REAL_DATA / name).read_bytes()
