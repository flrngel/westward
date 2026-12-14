"""Estimate motor vehicle pace from the same tracked body across camera exposures."""

import json
from collections import deque
from pathlib import Path
from statistics import median

from .oncoming import estimate

MODEL = None


class LeadHistory:
    def __init__(self):
        self.rows = deque(maxlen=9)
        self.odometer = 0.0

    def update(self, now, vehicle, main, wide, features, baseline, lamps):
        if features is None:
            self.rows.clear()
            return None
        _, observed, ego, gap = features[:4]
        key = next(
            o["trackId"]
            for o in (main, wide)
            if o and "trackId" in o and abs(o["gapM"] - gap) < 0.2
        )
        rows = self.rows
        if rows:
            t, _, last, speed, owner, _ = rows[-1]
            dt = now - t
            if (
                key != owner
                or not 0 < dt < 0.35
                or abs(gap - last + ego * dt) > 3 + 24 * dt
            ):
                rows.clear()
            else:
                self.odometer += 0.5 * (speed + ego) * dt
        pos = self.odometer + gap
        rows.append((now, pos, gap, ego, key, observed))
        if len(rows) < 3:
            return None
        rates = [
            (pos - p) / (now - t) for t, p, *_ in list(rows)[:-1] if now - t > 0.31
        ]
        if not rates:
            return None
        velocities = [v for *_, v in rows]
        spread = max(rates) - min(rates)
        slope = median(rates)
        return [
            *features,
            baseline,
            len(rows),
            slope,
            rates[0],
            rates[-1],
            spread,
            median(velocities),
            min(velocities),
            max(velocities),
            vehicle["longitudinalAccelMps2"],
            abs(vehicle["yawRateDegS"]),
            int(bool(lamps)),
        ]


def predict(values, model=None):
    global MODEL
    gap = values[3]
    baseline, count, slope = values[14:17]
    if model is None:
        if MODEL is None:
            MODEL = json.loads(Path(__file__).with_suffix(".json").read_text())
        model = MODEL
    predicted = max(0.0, estimate(model, values))
    # When the camera reports a brake light, stopped leader, or lateral cut-in,
    # history may make the estimate more conservative but cannot raise it.
    if (
        values[-1]
        or values[11] > 0.1
        or values[6] > 1.55
        or slope < 1.0
        or count < 4
        or values[20] < 1.0
        or gap < 5.0
    ):
        predicted = min(baseline, predicted)
    # Allow at most 1.5 m/s of additional lead motion on this observation.
    return 0.5 * (baseline + min(predicted, baseline + 3.0))
