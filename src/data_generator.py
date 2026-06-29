"""Synthetic data generator with KNOWN hidden coefficients.

Because *we* choose the true weights, we can later prove the learner works by
checking it rediscovers them (see plots.weight_convergence). The generator uses
the same additive-linear form as the model plus Gaussian noise, so a perfect
learner would converge exactly onto these numbers. Real demand is messier; the
linear model captures the dominant drivers and the framework extends to richer
features.
"""
import csv
from datetime import date, timedelta

import numpy as np

from . import config

# ---- the hidden truth the learner must rediscover (covers per hour) --------
TRUE_HOUR_BASE = {
    11: 8,  12: 25, 13: 28, 14: 15, 15: 6,
    16: 5,  17: 10, 18: 22, 19: 35, 20: 38, 21: 26, 22: 12,
}
TRUE_WEEKEND = 10.0      # extra covers/hour on Sat & Sun
TRUE_WEATHER = -15.0     # covers/hour lost at full bad-weather severity (x in [0,1])
TRUE_HOLIDAY = 8.0       # extra covers/hour on holidays
NOISE_SIGMA = 3.0        # per-hour Gaussian noise

# fixed holidays as (month, day)
HOLIDAYS = {(1, 1), (2, 14), (7, 4), (11, 26), (12, 24), (12, 25), (12, 31)}


def true_weights():
    """Return (weight_vector, feature_names) aligned with FeatureSpace ordering."""
    from .features import FeatureSpace

    fs = FeatureSpace()
    w = np.zeros(fs.dim)
    for i, h in enumerate(config.HOURS):
        w[i] = TRUE_HOUR_BASE[h]
    base = len(config.HOURS)
    w[base + 0] = TRUE_WEEKEND
    w[base + 1] = TRUE_WEATHER
    w[base + 2] = TRUE_HOLIDAY
    return w, fs.names


def build_calendar(start, n_days, seed=config.DEFAULT_SEED):
    """A list of day-context dicts with deterministic weather & holidays."""
    rng = np.random.default_rng(seed)
    cal = []
    for i in range(n_days):
        d = start + timedelta(days=i)
        if rng.random() < 0.70:
            weather = 0.0                                # clear day
        else:
            weather = round(float(rng.uniform(0.2, 1.0)), 2)   # some bad weather
        cal.append({
            "date": d.isoformat(),
            "dow": config.DOW_NAMES[d.weekday()],
            "weekend": d.weekday() in config.WEEKEND_WEEKDAYS,
            "weather": weather,
            "holiday": (d.month, d.day) in HOLIDAYS,
        })
    return cal


def true_covers_by_hour(ctx, rng=None, noise=True):
    """Ground-truth covers for each operating hour of a day."""
    out = {}
    for h in config.HOURS:
        mean = (TRUE_HOUR_BASE[h]
                + (TRUE_WEEKEND if ctx["weekend"] else 0.0)
                + TRUE_WEATHER * ctx["weather"]
                + (TRUE_HOLIDAY if ctx["holiday"] else 0.0))
        if noise and rng is not None:
            mean += rng.normal(0.0, NOISE_SIGMA)
        out[h] = max(0, int(round(mean)))
    return out


def generate_history(start=None, n_days=180, seed=config.DEFAULT_SEED, out_file=None):
    """Write a long-format history.csv (one row per day-hour) for submission."""
    start = start or date(2025, 1, 1)
    out_file = out_file or config.HISTORY_FILE
    rng = np.random.default_rng(seed + 1)
    cal = build_calendar(start, n_days, seed=seed)

    rows = []
    for ctx in cal:
        covers = true_covers_by_hour(ctx, rng=rng, noise=True)
        for h in config.HOURS:
            rows.append({
                "date": ctx["date"], "dow": ctx["dow"], "weekend": ctx["weekend"],
                "weather": ctx["weather"], "holiday": ctx["holiday"],
                "hour": h, "covers": covers[h],
            })

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["date", "dow", "weekend", "weather", "holiday", "hour", "covers"]
        )
        w.writeheader()
        w.writerows(rows)
    return out_file, len(rows)
