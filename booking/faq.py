from __future__ import annotations

from pathlib import Path

import yaml

FAQ_TOPICS: tuple[str, ...] = (
    "waitlist", "visit_length", "arrival", "fasting", "cancel_policy", "insurance", "new_patients",
    "referral", "location", "video_visit", "np_pa", "bundle", "urgency", "same_doctor", "who_took_over",
)


class FAQ:
    def __init__(self, path: str | Path):
        with open(path, encoding="utf-8") as f:
            self._answers: dict[str, str] = yaml.safe_load(f)
        self.topics: tuple[str, ...] = tuple(self._answers)

    def answer(self, topic: str, values: dict) -> str:
        if topic not in self._answers:
            raise ValueError(f"unknown FAQ topic: {topic!r}")
        try:
            return self._answers[topic].format_map(values)
        except KeyError as e:
            raise ValueError(f"FAQ topic {topic!r} needs value {e.args[0]!r}") from e
