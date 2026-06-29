"""Staffing: turn an hourly covers forecast into a staff schedule.

Staffing is a *derivation* off the covers forecast, not a separate prediction:
  staff_in_role = max(min_on_shift, ceil(covers_per_hour / covers_per_staff))
Then hourly demand is rolled up into shift blocks (a person is hired for a shift,
not a single hour), staffing each shift to its busiest hour.
"""
import json
import math

from . import config

LUNCH_HOURS = [h for h in config.HOURS if h < 16]
DINNER_HOURS = [h for h in config.HOURS if h >= 16]
SHIFTS = {"lunch": LUNCH_HOURS, "dinner": DINNER_HOURS}


def load_roles(path=None):
    with open(path or config.STAFF_FILE) as f:
        return json.load(f)["roles"]


def staff_needed(covers, role):
    """Headcount for one role at a given covers level, respecting the minimum."""
    by_ratio = math.ceil(max(covers, 0) / role["covers_per_staff"])
    return max(role["min_on_shift"], by_ratio)


def schedule_hour(covers, roles):
    return {role["name"]: staff_needed(covers, role) for role in roles}


def schedule_day(covers_by_hour, roles=None):
    """Return per-hour headcounts and the rolled-up per-shift schedule."""
    roles = roles or load_roles()
    hourly = {h: schedule_hour(covers_by_hour.get(h, 0), roles) for h in config.HOURS}

    shifts = {}
    for shift, hours in SHIFTS.items():
        shifts[shift] = {}
        for role in roles:
            # staff the shift to its busiest hour
            shifts[shift][role["name"]] = max(hourly[h][role["name"]] for h in hours)
    return {"hourly": hourly, "shifts": shifts, "roles": [r["name"] for r in roles]}


def total_labor_hours(schedule):
    """Total person-hours implied by the shift schedule (a cost proxy)."""
    total = 0
    for shift, hours in SHIFTS.items():
        total += sum(schedule["shifts"][shift].values()) * len(hours)
    return total
