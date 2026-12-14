"""Estimate lead velocity from the angular expansion of tracked windshield boxes."""

import json
import math
from collections import deque
from pathlib import Path
from statistics import median

from drivers.local_vision.oncoming import estimate

MODEL = None


class OpticalExpansion:
    def __init__(self):
        self.history = {key: deque(maxlen=9) for key in ("main", "wide")}

    def observe(self, bus, main, wide, gap, speed, lamps):
        ego = bus["wheelSpeedMps"]
        features = []
        for view, obj in (("main", main), ("wide", wide)):
            h = self.history[view]
            if (
                not obj
                or obj["kind"] not in ("car", "truck", "bus")
                or obj.get("clippedSide")
                or obj["gapM"] < 3
                or obj["gapM"] > 75
            ):
                h.clear()
                continue
            x, y, w, b = obj["imageBox"]
            cx, cy = x + w / 2, y + b / 2
            if w < 7 or b < 5 or cx - w / 2 < 1.5 or cx + w / 2 > 318.5:
                h.clear()
                continue
            kind, key = obj["kind"], obj.get("trackId")
            z = obj["gapM"] + 2.33
            if h:
                old = h[-1]
                if (
                    key is not None
                    and old[6] is not None
                    and key != old[6]
                    or kind != old[7]
                    or abs(cx - old[0]) > max(4.0, 0.31 * w)
                    or abs(cy - old[1]) > max(3.0, 0.31 * b)
                    or abs(math.log(w / old[2])) > 0.38
                    or abs(math.log(b / old[3])) > 0.38
                    or abs(z - old[4]) > 3 + 0.18 * ego
                ):
                    h.clear()
            h.append((cx, cy, w, b, z, ego, key, kind))
            if len(h) < 3 or gap is None or abs(gap - obj["gapM"]) > 0.45 or speed is None:
                continue
            growth = [[], [], []]
            for i, (ax, ay, aw, ab, az, old_ego, *_) in enumerate(list(h)[-2::-1], 1):
                if i < 2:
                    continue
                for k, term in enumerate([(aw / w - 1) * az, (ab / b - 1) * az, z - az]):
                    growth[k].append((ego + old_ego) * 0.5 + term / (i * 0.2))
            stats = []
            for series in growth:
                stats.extend(max(-40.0, min(45.0, q)) for q in (median(series), max(series) - min(series)))
            features.append(
                [
                    ego,
                    gap,
                    speed,
                    len(h),
                    float(view == "wide"),
                    float(key is not None),
                    abs(obj["rightM"]),
                    obj["confidence"],
                    w,
                    b,
                    w / b,
                    abs(cx - 160) / w,
                    abs(bus["yawRateDegS"]),
                    bus["pitchDeg"],
                    bus["longitudinalAccelMps2"],
                    int(bool(lamps)),
                    obj["kind"] == "car",
                    (abs(main["gapM"] - wide["gapM"]) if main and wide else 85),
                    *stats,
                ]
            )
        return max(features, key=lambda f: (f[3], not f[4]), default=None)


def calibrated(x, model=None):
    global MODEL
    base = x[2]
    if model is None:
        if MODEL is None:
            MODEL = json.loads(Path(__file__).with_suffix(".json").read_text())
        model = MODEL
    pace = max(0.0, estimate(model, x))
    # A fresh lamp or unsteady sideways motion may only lower the pace.
    # A positive adjustment needs independent agreement between expanding
    # pixel width, height and ground range. No synthetic motion at rest.
    rising = (
        not x[15]
        and x[0] > 0.5
        and x[1] > 5
        and x[12] < 6
        and x[3] >= 4
        and x[6] < 1.6
        and min(x[18], x[20], x[22]) > max(1.25, base + 0.45)
    )
    return max(0.0, base + max(-1.0, min(2.75 if rising else 0.0, 0.72 * (pace - base))))
