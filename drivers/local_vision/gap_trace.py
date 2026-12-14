"""Use relative camera motion when the front detector switches views."""

from collections import deque

import json
from pathlib import Path
from .range_quality import features, MOTORS, probability

MODEL = None


class GapTrace:
    def __init__(self):
        self.rows = deque(maxlen=7)
        self.distance = 0.0
        self.recent = 0

    def update(self, b, main, wide, sources, tracks, bands, speed):
        raw = min(sources.values(), default=None)
        ego = b["wheelSpeedMps"]
        self.distance += ego * 0.2
        rows = list(self.rows)
        self.rows.append((raw, self.distance))
        if (
            raw is None
            or raw < 4
            or raw > 45
            or speed is None
            or ego < 0.2
            or any(
                g < raw + 1.5
                for k, g in sources.items()
                if k not in ("frontMain", "frontWide")
            )
        ):
            return
        is_wide = bool(
            wide and wide["gapM"] == raw and (not main or main["gapM"] != raw)
        )
        obj, other = (wide, main) if is_wide else (main, wide)
        if (
            not obj
            or obj["kind"] not in MOTORS
            or obj["gapM"] != raw
            or obj.get("clippedSide")
        ):
            return
        vector = features(
            obj, other, tracks, is_wide, bands, ego, [r[0] for r in rows[-4:]]
        )
        rates = []
        for i in (1, 2, 3, 5, 7):
            if len(rows) < i or rows[-i][0] is None:
                rates.append(-50.0)
            else:
                rates.append(
                    max(
                        -40.0,
                        min(
                            40.0,
                            (raw - rows[-i][0] + self.distance - rows[-i][1])
                            / (i * 0.2),
                        ),
                    )
                )
        return [
            *vector,
            speed,
            *rates,
            abs(b["yawRateDegS"]),
            b["pitchDeg"],
            b["longitudinalAccelMps2"],
        ]

    def opening(self, values, gap, raw, ego):
        global MODEL
        if not braking_room(ego, gap):
            self.recent = 0
            return False
        if raw is None:
            self.recent = max(0, self.recent - 1)
            return self.recent > 0
        self.recent = 0
        if not values:
            return False
        if MODEL is None:
            MODEL = json.loads(Path(__file__).with_suffix(".json").read_text())
        if probability(MODEL, values) >= MODEL["threshold"]:
            self.recent = 3
            return True
        return False


def braking_room(ego, gap):
    # Re-evaluate even during a brief track loss. Require the distance to
    # stop behind a stationary obstacle after two observation intervals.
    return ego > 3 and gap is not None and gap > 2.7 + 0.4 * ego + ego**2 / (2 * 5.6)
