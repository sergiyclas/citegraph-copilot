"""Trimming dead time out of the demo capture.

A research run spends fifteen to twenty seconds on real model work, showing
nothing but a typing indicator. Left in, a short teaser is mostly spinner: the
first recording spent 28 of its 73 seconds waiting.

Waits are shortened rather than removed. Cutting one entirely would make the
answer appear the instant the question was asked, which misrepresents what the
system does.
"""

from itertools import pairwise

import pytest

from scripts.record_demo import WAIT_KEEP_SECONDS, cap_total, keep_ranges


def total_of(ranges):
    return sum(end - begin for begin, end in ranges)


def test_a_capture_with_no_waiting_is_left_alone():
    assert keep_ranges([], 40.0) == [(0.0, 40.0)]


def test_a_wait_is_shortened_not_removed():
    """The viewer should still see that the system was working."""
    ranges = keep_ranges([(5.0, 25.0)], 40.0)

    kept_during_wait = [r for r in ranges if r[0] >= 5.0 and r[1] <= 25.0]
    assert kept_during_wait, "the wait vanished entirely"
    assert total_of(kept_during_wait) == pytest.approx(WAIT_KEEP_SECONDS, abs=0.01)


def test_content_either_side_of_a_wait_survives():
    ranges = keep_ranges([(5.0, 25.0)], 40.0)

    assert (0.0, 5.0) in ranges, "the question being asked was cut"
    assert (25.0, 40.0) in ranges, "the answer was cut"


def test_several_waits_are_each_shortened():
    ranges = keep_ranges([(4.0, 22.0), (30.0, 44.0), (50.0, 61.0)], 70.0)
    removed = 70.0 - total_of(ranges)

    # 43 seconds of waiting, of which 3 x 1.6 is kept.
    assert removed == pytest.approx(43.0 - 3 * WAIT_KEEP_SECONDS, abs=0.01)


def test_ranges_stay_in_order_and_do_not_overlap():
    ranges = keep_ranges([(4.0, 22.0), (30.0, 44.0)], 60.0)

    for (_, end), (begin, _) in pairwise(ranges):
        assert begin >= end


def test_a_wait_shorter_than_the_floor_is_untouched():
    """A fast run should not be padded out to the keep length."""
    ranges = keep_ranges([(5.0, 5.9)], 20.0)
    assert total_of(ranges) == pytest.approx(20.0, abs=0.01)


def test_a_wait_running_to_the_end_leaves_no_trailing_gap():
    ranges = keep_ranges([(5.0, 30.0)], 30.0)
    assert max(end for _, end in ranges) <= 30.0


def test_slivers_are_dropped():
    """Sub-frame ranges produce empty concat segments that ffmpeg rejects."""
    ranges = keep_ranges([(0.05, 10.0)], 20.0)
    assert all(end - begin > 0.15 for begin, end in ranges)


def test_cap_stops_at_the_budget():
    capped = cap_total([(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)], budget=15.0)
    assert total_of(capped) == pytest.approx(15.0, abs=0.01)


def test_cap_keeps_whole_ranges_where_it_can():
    capped = cap_total([(0.0, 10.0), (10.0, 20.0)], budget=25.0)
    assert capped == [(0.0, 10.0), (10.0, 20.0)]


def test_cap_does_not_emit_a_sliver_at_the_boundary():
    capped = cap_total([(0.0, 10.0), (10.0, 20.0)], budget=10.2)
    assert all(end - begin > 0.4 for begin, end in capped)
