"""Feature extraction: turn a (day, hour) into a numeric feature vector.

Design note — features are deliberately kept on comparable scales (all 0/1
except `weather` which is already 0..1). That keeps the LMS stability bound
(0 < eta < 2 / |x|^2) uniform across weights, so a single learning rate works
for every coefficient. See README "Why normalisation matters".

We use one indicator per operating hour as the per-hour BASELINE (intercept).
There is no separate global bias term on purpose: a global bias plus a full set
of hour indicators would be perfectly collinear (the dummy-variable trap) and
make the learning problem singular.
"""
import numpy as np

from . import config


class FeatureSpace:
    def __init__(self):
        self.hour_names = [f"hour_{h}" for h in config.HOURS]
        self.other_names = ["weekend", "weather", "holiday"]
        self.names = self.hour_names + self.other_names
        self.dim = len(self.names)
        self._hour_index = {h: i for i, h in enumerate(config.HOURS)}
        self._base = len(self.hour_names)

    def vector(self, hour, weekend, weather, holiday):
        """Return the feature vector for one hourly slot."""
        x = np.zeros(self.dim)
        x[self._hour_index[hour]] = 1.0                 # this hour's indicator
        x[self._base + 0] = 1.0 if weekend else 0.0
        x[self._base + 1] = float(weather)              # severity in [0, 1]
        x[self._base + 2] = 1.0 if holiday else 0.0
        return x

    def index(self, name):
        return self.names.index(name)
