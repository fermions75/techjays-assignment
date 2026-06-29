"""The brain: an online linear forecaster for covers (customers) per hour.

This is NOT a one-shot model. Every manager correction nudges the coefficients
via one step of gradient descent on squared error (the LMS / Widrow-Hoff rule):

        w  <-  w + eta_t * (actual - predicted) * x

with a decaying learning rate eta_t = eta0 / (1 + kappa * t) so the model learns
fast early and settles quietly later (Robbins-Monro). Because each weight maps to
an interpretable driver (a given hour, weekend, weather, holiday), we can both
explain predictions and watch the coefficients converge.
"""
import json
from pathlib import Path

import numpy as np

from . import config
from .features import FeatureSpace


class CoversModel:
    def __init__(self, learning_rate=None, decay=None):
        self.fs = FeatureSpace()
        self.weights = np.zeros(self.fs.dim)
        self.eta0 = config.LEARNING_RATE if learning_rate is None else learning_rate
        self.kappa = config.LEARNING_RATE_DECAY if decay is None else decay
        self.t = 0  # number of learning steps taken so far

    # ---- prediction -------------------------------------------------------
    def predict_hour_raw(self, hour, weekend, weather, holiday):
        x = self.fs.vector(hour, weekend, weather, holiday)
        return float(self.weights @ x)

    def predict_hour(self, hour, weekend, weather, holiday):
        # Covers can't be negative; clamp only the *reported* number, never the
        # value used for learning (clamping the gradient would bias the fit).
        return max(0.0, self.predict_hour_raw(hour, weekend, weather, holiday))

    def predict_day(self, ctx):
        """ctx: dict with keys weekend, weather, holiday. -> {hour: covers}."""
        return {
            h: self.predict_hour(h, ctx["weekend"], ctx["weather"], ctx["holiday"])
            for h in config.HOURS
        }

    def predict_total(self, ctx):
        return sum(self.predict_day(ctx).values())

    # ---- learning ---------------------------------------------------------
    def _eta(self):
        return self.eta0 / (1.0 + self.kappa * self.t)

    def learn_hour(self, hour, weekend, weather, holiday, actual):
        """One LMS update for a single hourly observation. Returns the error."""
        x = self.fs.vector(hour, weekend, weather, holiday)
        pred = float(self.weights @ x)
        error = actual - pred
        self.weights += self._eta() * error * x
        self.t += 1
        return error

    def learn_from_correction(self, ctx, actual_by_hour=None, actual_total=None):
        """Apply a manager correction — the heart of the feedback loop.

        - actual_by_hour: {hour: covers}  -> learn each hour directly.
        - actual_total:   a single number -> split across hours using the
          model's *current* predicted shape, then learn each hour.

        `ctx` carries the TRUE exogenous context (e.g. "it actually rained,
        severity 0.8"). Because that feature is then active in x, the gradient
        credits the weather weight for the miss instead of smearing the error
        across every coefficient. That is how "85 because of rain" teaches the
        model about rain rather than poisoning the Saturday baseline.
        """
        if actual_by_hour is None:
            if actual_total is None:
                raise ValueError("provide actual_by_hour or actual_total")
            pred = self.predict_day(ctx)
            denom = sum(pred.values())
            if denom <= 0:
                share = {h: 1.0 / len(config.HOURS) for h in config.HOURS}
            else:
                share = {h: pred[h] / denom for h in config.HOURS}
            actual_by_hour = {h: actual_total * share[h] for h in config.HOURS}

        errors = {}
        for h in config.HOURS:
            errors[h] = self.learn_hour(
                h, ctx["weekend"], ctx["weather"], ctx["holiday"], actual_by_hour[h]
            )
        return errors

    # ---- persistence ------------------------------------------------------
    def state(self):
        return {
            "weights": self.weights.tolist(),
            "t": self.t,
            "eta0": self.eta0,
            "kappa": self.kappa,
            "feature_names": self.fs.names,
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.state(), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            s = json.load(f)
        m = cls(learning_rate=s["eta0"], decay=s["kappa"])
        m.weights = np.array(s["weights"], dtype=float)
        m.t = s["t"]
        return m
