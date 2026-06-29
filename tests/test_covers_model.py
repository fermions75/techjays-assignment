"""Tests for the online learner — does it actually converge?"""
import numpy as np

from src import config
from src.covers_model import CoversModel
from src.features import FeatureSpace


def _make_target():
    """A hidden linear truth the learner should rediscover."""
    fs = FeatureSpace()
    w = np.zeros(fs.dim)
    for i, _ in enumerate(config.HOURS):
        w[i] = 10 + i           # arbitrary per-hour bases
    w[fs.index("weekend")] = 12.0
    w[fs.index("weather")] = -20.0
    w[fs.index("holiday")] = 6.0
    return fs, w


def test_converges_to_true_weights():
    fs, true_w = _make_target()
    model = CoversModel(learning_rate=0.1, decay=0.001)
    rng = np.random.default_rng(0)

    for _ in range(4000):
        hour = rng.choice(config.HOURS)
        weekend = bool(rng.integers(0, 2))
        weather = float(rng.choice([0.0, 0.0, 0.5, 1.0]))
        holiday = bool(rng.integers(0, 2))
        x = fs.vector(hour, weekend, weather, holiday)
        target = float(true_w @ x)
        model.learn_hour(hour, weekend, weather, holiday, target)

    err = np.abs(model.weights - true_w)
    assert err.max() < 1.0, f"weights did not converge: max abs error {err.max():.3f}"


def test_error_decreases_over_time():
    fs, true_w = _make_target()
    model = CoversModel(learning_rate=0.1, decay=0.001)
    rng = np.random.default_rng(1)
    errors = []
    for _ in range(2000):
        hour = rng.choice(config.HOURS)
        x = fs.vector(hour, False, 0.0, False)
        target = float(true_w @ x) + rng.normal(0, 2)
        e = model.learn_hour(hour, False, 0.0, False, target)
        errors.append(abs(e))
    early = np.mean(errors[:200])
    late = np.mean(errors[-200:])
    assert late < early * 0.5, f"error did not shrink: early {early:.1f} late {late:.1f}"


def test_correction_moves_prediction_toward_actual():
    model = CoversModel()
    ctx = {"weekend": False, "weather": 0.0, "holiday": False}
    before = model.predict_total(ctx)          # starts at 0
    for _ in range(20):
        model.learn_from_correction(ctx, actual_total=300)
    after = model.predict_total(ctx)
    assert before < after <= 320, f"prediction did not track actual: {before}->{after}"
