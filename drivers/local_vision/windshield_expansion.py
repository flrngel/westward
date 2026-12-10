"""Measure changes in the same visible motor-vehicle silhouette in two forward cameras."""

import math
from collections import deque
from statistics import median

LENSES = ("front-main", "front-narrow")
FOCAL = (343.121, 507.478)


class ExpansionHistory:
    def __init__(self):
        self.hist = {}

    def update(self, tracks, bus, now):
        # Track IDs exist only inside the camera estimator. A gap ends the history.
        self.hist = {k: q for k, q in self.hist.items() if now - q[-1][0] < 0.41}
        result = {}
        v = bus["wheelSpeedMps"]
        for t in tracks:
            shape = t.get("body") or {}
            c = shape.get("center")
            if (
                t["kind"] not in ("car", "truck", "bus")
                or not c
                or not 5 < c[1] < 66
                or abs(c[0]) > max(4, 0.32 * c[1])
                or t.get("ageS", 1) > 0.03
                or t.get("cycleAmbiguous")
                or shape.get("occludedSide")
                or abs(bus["yawRateDegS"]) > 8
            ):
                continue
            boxes = [(t.get("imageBoxes") or {}).get(n) for n in LENSES]
            if any(
                b is None
                or min(b[2:]) < 7
                or min(b[0], b[1], 320 - b[0] - b[2], 180 - b[1] - b[3]) < 2
                for b in boxes
            ):
                continue
            b0, b1 = boxes
            ray = [(b[0] + b[2] * 0.5 - 160) / f for b, f in zip(boxes, FOCAL)]
            widths = [b[2] / f for b, f in zip(boxes, FOCAL)]
            if (
                abs(ray[0] - ray[1]) > max(0.014, 0.27 * min(widths))
                or abs(math.log(widths[0] / widths[1])) > 0.30
            ):
                continue
            q = self.hist.setdefault(t["id"], deque(maxlen=8))
            if q and (
                now - q[-1][0] > 0.26
                or now <= q[-1][0]
                or abs(q[-1][6] - ray[0]) > max(0.018, 0.4 * widths[0])
            ):
                q.clear()
            q.append((now, b0[2], b0[3], b1[2], b1[3], v, ray[0]))
            if len(q) < 4 or t.get("relativeForwardMps") is None:
                continue
            rates = [[] for _ in range(4)]
            for other in q:
                dt = now - other[0]
                if dt < 0.39:
                    continue
                for j in range(4):
                    rates[j].append(math.log(q[-1][j + 1] / other[j + 1]) / dt)
            if any(not a for a in rates):
                continue
            axis = abs(((shape.get("axisDeg") or 0) + 90) % 180 - 90)
            ce = [median(a) for a in rates]
            result[t["id"]] = [
                v,
                t["relativeForwardMps"] + v,
                c[1],
                c[0],
                axis,
                t.get("relativeRightMps") or 0,
                abs(bus["yawRateDegS"]),
                bus["pitchDeg"],
                bus.get("longitudinalAccelMps2", 0),
                now - q[0][0],
                t["confidence"],
                shape.get("boxIoU", 0),
                float(t["kind"] == "truck"),
                float(t["kind"] == "bus"),
                shape.get("lengthM", 0),
                shape.get("widthM", 0),
                t.get("stationaryObservedS", 0),
                *ray,
                *widths,
                b0[3] / FOCAL[0],
                b1[3] / FOCAL[1],
                *ce,
                *(max(a) - min(a) for a in rates),
                max(ce) - min(ce),
            ]
        return result
