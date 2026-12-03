from __future__ import annotations

import re

RED_FLAGS: list[str] = [
    r"chest (pain|hurts?|tight)",
    r"can'?t breathe",
    r"cannot breathe",
    r"trouble breathing",
    r"kill myself",
    r"suicid",
    r"overdos",
    r"stroke",
    r"unconscious",
    r"severe bleeding",
    r"worst headache",
    r"slurr",
    r"(weak|numb)\w* on (one|my left|my right|the left|the right) side",
    r"(lost|losing|loss of) (my )?(vision|sight)",
    r"cough\w* (up )?blood",
    r"passed out|faint",
]


def check(text: str) -> str | None:
    """Return the first red-flag pattern found in `text`, else None. Keyword match: favors recall."""
    lowered = text.lower()
    for pattern in RED_FLAGS:
        if re.search(pattern, lowered):
            return pattern
    return None
