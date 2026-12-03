"""Interval math for the booking agent: merge, subtract, intersect and slot search."""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterable, Iterator

Span = tuple[datetime, datetime]


# ====================================================================== Part A
@dataclass(frozen=True, order=True)
class Slot:
    start: datetime
    provider_id: str
    end: datetime


@dataclass
class Provider:
    provider_id: str
    working: list[Span]                       # e.g. [(Mon 09:00, Mon 17:00), ...]
    booked: list[Span] = field(default_factory=list)


def merge_intervals(spans: Iterable[Span]) -> list[Span]:
    """Merge overlapping or touching spans. Input may be unsorted."""
    merged: list[list[datetime]] = []
    for start, end in sorted(spans):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def subtract(working: Iterable[Span], busy: Iterable[Span]) -> list[Span]:
    """working minus busy, both may be unsorted / overlapping."""
    busy_m = merge_intervals(busy)
    free: list[Span] = []
    for w_start, w_end in merge_intervals(working):
        cursor = w_start
        for b_start, b_end in busy_m:
            if b_end <= cursor or b_start >= w_end:
                continue
            if b_start > cursor:
                free.append((cursor, b_start))
            cursor = max(cursor, b_end)
        if cursor < w_end:
            free.append((cursor, w_end))
    return free


def _align_up(t: datetime, step: timedelta) -> datetime:
    midnight = t.replace(hour=0, minute=0, second=0, microsecond=0)
    offset = t - midnight
    steps = -(-offset // step)  # ceil division on timedelta
    return midnight + steps * step


def _provider_slots(p: Provider, duration: timedelta, earliest: datetime, step: timedelta) -> Iterator[Slot]:
    for gap_start, gap_end in subtract(p.working, p.booked):
        t = _align_up(max(gap_start, earliest), step)
        while t + duration <= gap_end:
            yield Slot(t, p.provider_id, t + duration)
            t += step


def find_slots(
    providers: Iterable[Provider],
    duration_min: int,
    n: int,
    earliest: datetime,
    step_min: int = 15,
) -> list[Slot]:
    """First n free slots across providers, ordered by (start, provider_id).

    Slot starts are aligned to step_min from midnight. A slot must fit inside
    working hours and must not overlap any booking.
    """
    if duration_min <= 0 or step_min <= 0:
        raise ValueError("duration_min and step_min must be positive")
    duration, step = timedelta(minutes=duration_min), timedelta(minutes=step_min)
    streams = [_provider_slots(p, duration, earliest, step) for p in providers]
    out: list[Slot] = []
    for slot in heapq.merge(*streams):
        if len(out) >= n:
            break
        out.append(slot)
    return out


def intersect(a: Iterable[Span], b: Iterable[Span]) -> list[Span]:
    """Overlap of two span lists. Both may be unsorted / overlapping."""
    xs, ys = merge_intervals(a), merge_intervals(b)
    out: list[Span] = []
    i = j = 0
    while i < len(xs) and j < len(ys):
        start = max(xs[i][0], ys[j][0])
        end = min(xs[i][1], ys[j][1])
        if start < end:
            out.append((start, end))
        if xs[i][1] < ys[j][1]:
            i += 1
        else:
            j += 1
    return out
