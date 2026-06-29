"""Tests for staffing derivation: minimums, scaling, shift peaks."""
from src import config, staffing


def _roles():
    return [
        {"name": "Server", "station": "front", "covers_per_staff": 20, "min_on_shift": 2},
        {"name": "Chef", "station": "kitchen", "covers_per_staff": 25, "min_on_shift": 1},
    ]


def test_minimum_respected_when_empty():
    s = staffing.schedule_hour(0, _roles())
    assert s["Server"] == 2     # min applies even with no covers
    assert s["Chef"] == 1


def test_scales_with_covers():
    s = staffing.schedule_hour(100, _roles())
    assert s["Server"] == 5     # ceil(100/20)
    assert s["Chef"] == 4       # ceil(100/25)


def test_shift_staffed_to_peak_hour():
    covers = {h: 0 for h in config.HOURS}
    covers[20] = 200            # one big dinner hour
    sched = staffing.schedule_day(covers, _roles())
    # dinner shift must cover the peak: ceil(200/20) = 10 servers
    assert sched["shifts"]["dinner"]["Server"] == 10
    # lunch shift saw no covers -> only the minimum
    assert sched["shifts"]["lunch"]["Server"] == 2
