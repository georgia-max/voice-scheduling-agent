import json
from datetime import datetime, timedelta

import pytest

from booking import slots as b

DAY = datetime(2026, 12, 8)  # a Tuesday


def t(h, m=0):
    return DAY.replace(hour=h, minute=m)


# ====================================================================== Part A
class TestMergeAndSubtract:
    def test_merge_overlapping_touching_unsorted(self):
        spans = [(t(13), t(14)), (t(9), t(10)), (t(9, 30), t(11)), (t(11), t(12))]
        assert b.merge_intervals(spans) == [(t(9), t(12)), (t(13), t(14))]

    def test_merge_empty(self):
        assert b.merge_intervals([]) == []

    def test_subtract(self):
        free = b.subtract([(t(9), t(17))], [(t(10), t(11)), (t(10, 30), t(12)), (t(16), t(18))])
        assert free == [(t(9), t(10)), (t(12), t(16))]

    def test_subtract_fully_booked(self):
        assert b.subtract([(t(9), t(10))], [(t(8), t(11))]) == []


class TestFindSlots:
    def test_basic_order_across_providers(self):
        lee = b.Provider("Lee", [(t(9), t(12))], [(t(9), t(10, 30))])
        patel = b.Provider("Patel", [(t(10), t(16))])
        slots = b.find_slots([lee, patel], duration_min=30, n=4, earliest=DAY)
        assert [(s.start, s.provider_id) for s in slots] == [
            (t(10), "Patel"),
            (t(10, 15), "Patel"),
            (t(10, 30), "Lee"),
            (t(10, 30), "Patel"),   # same start: ordered by provider_id
        ]
        assert all(s.end - s.start == timedelta(minutes=30) for s in slots)

    def test_slot_must_fit_in_gap(self):
        p = b.Provider("A", [(t(9), t(10))], [(t(9, 20), t(9, 50))])
        # gap 09:00-09:20 too short for 30 min, 09:50-10:00 too short
        assert b.find_slots([p], 30, 5, DAY) == []

    def test_earliest_and_alignment(self):
        p = b.Provider("A", [(t(9), t(11))])
        slots = b.find_slots([p], 30, 2, earliest=t(9, 7))
        assert [s.start for s in slots] == [t(9, 15), t(9, 30)]

    def test_no_overlap_with_any_booking(self):
        booked = [(t(9, 10), t(9, 40)), (t(11), t(11, 5))]
        p = b.Provider("A", [(t(9), t(12))], booked)
        for s in b.find_slots([p], 30, 50, DAY):
            assert all(s.end <= bs or s.start >= be for bs, be in booked)

    def test_multiple_working_blocks(self):
        p = b.Provider("A", [(t(13), t(14)), (t(9), t(10))])  # unsorted, lunch gap
        starts = [s.start for s in b.find_slots([p], 60, 5, DAY)]
        assert starts == [t(9), t(13)]

    def test_n_limits_output(self):
        p = b.Provider("A", [(t(0), t(23))])
        assert len(b.find_slots([p], 15, 3, DAY)) == 3


class TestIntersect:
    def test_overlap(self):
        assert b.intersect([(t(8), t(17))], [(t(12), t(20))]) == [(t(12), t(17))]

    def test_disjoint_is_empty(self):
        assert b.intersect([(t(8), t(12))], [(t(13), t(17))]) == []

    def test_many_to_many_unsorted(self):
        working = [(t(13), t(17)), (t(8), t(12))]
        window = [(t(11), t(14))]
        assert b.intersect(working, window) == [(t(11), t(12)), (t(13), t(14))]
