"""Lane-relative history at the camera control rate, reset on identity changes."""

from statistics import median
from .traffic_pose import predictors, wrap


class LaneHistory:
    def __init__(self):
        self.rows = {}

    def observe(self, actors, lane, junction, speed, tracks):
        current = {}
        for a in actors:
            key = a["id"]
            track = tracks[key]
            shape = a.get("observedFootprint", a["footprint"])
            v = None
            if (
                track["relativeRightMps"] is not None
                and track["relativeForwardMps"] is not None
            ):
                v = (track["relativeRightMps"], track["relativeForwardMps"] + speed)
            f = predictors(a, shape, lane, junction, speed, v)
            if f is None:
                continue
            previous = self.rows.get(key, [])
            if previous and (
                abs(f[1] - previous[-1][1]) > 9 or abs(f[2] - previous[-1][2]) > 3.0
            ):
                previous = []
            current[key] = previous[-5:] + [f]
        self.rows = current
        return {key: self.encode(hist) for key, hist in current.items()}

    @staticmethod
    def encode(hist):
        f = hist[-1]
        out = [*f, len(hist)]
        for col in (2, 3, 5, 6, 11):
            values = [row[col] for row in hist]
            out.extend((median(values), max(values) - min(values), f[col] - values[0]))
        out.extend(
            (
                sum(row[17] == 0 for row in hist),
                sum(row[10] >= 2 for row in hist),
                wrap(f[3] - hist[0][3]),
                (f[1] - hist[0][1]) / (0.2 * max(len(hist) - 1, 1)) + f[16],
            )
        )
        return out
