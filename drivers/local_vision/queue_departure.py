"""Measure a near-stop leader using the same recent windshield tracks over time."""

from collections import deque
import math
import numpy as np


class QueueCamera:
    def __init__(self):
        self.history = deque(maxlen=6)

    def observe(self, now, vehicle, vision):
        main, wide = vision.get("mainLead"), vision.get("wideLead")
        v = vehicle["wheelSpeedMps"]
        if (
            not main
            or not wide
            or not vision["rangeObserved"]
            or vision.get("provisionalRange")
            or not (0 <= v <= 2.5)
            or abs(vehicle["yawRateDegS"]) > 4
            or vehicle["gear"] != "D"
            or vision["frontGapM"] is None
            or not 2.7 < vision["frontGapM"] < 7
        ):
            self.history.clear()
            return
        ident = main.get("trackId")
        if (
            ident is None
            or ident != wide.get("trackId")
            or any(
                a["kind"] not in ("car", "truck", "bus", "van")
                or not a["inPath"]
                or a["clippedSide"]
                or a.get("monocularGapM") is None
                or abs(a["rightM"]) > 1.55
                for a in (main, wide)
            )
        ):
            self.history.clear()
            return
        h = self.history
        if h and (abs(now - h[-1][0] - 0.2) > 0.015 or ident != h[-1][1]):
            h.clear()
        lamp = vision.get("rearBrakeFaces")
        panel = vision.get("trackedRearPanel")
        rows = []
        for a in (main, wide):
            x, y, w, bh = a["imageBox"]
            if w <= 0 or bh <= 0:
                h.clear()
                return
            rows.extend(
                (
                    a["monocularGapM"],
                    math.log(w),
                    math.log(bh),
                    x + w * 0.5,
                    y + bh,
                    a["confidence"],
                    a["rightM"],
                )
            )
        h.append(
            (
                now,
                ident,
                np.array(rows),
                v,
                vision["frontGapM"],
                float(bool(lamp)),
                bool(panel),
                panel["gapM"] if panel else 0.0,
            )
        )
        if len(h) < 4:
            return
        u = list(h)
        last = u[-1]
        x = [
            v,
            vehicle["longitudinalAccelMps2"],
            last[4],
            last[5],
            last[6],
            last[7],
            vision.get("closingMps") or 0.0,
            len(h),
            main["monocularGapM"] - wide["monocularGapM"],
            bool(vision.get("openingTrace")),
            *last[2],
        ]
        for n in (2, len(u) - 1):
            q = u[-1 - n :]
            dt = q[-1][0] - q[0][0]
            ego = sum((a[3] + b[3]) * 0.1 for a, b in zip(q, q[1:])) / dt
            x.extend(
                (
                    ego,
                    (last[4] - q[0][4]) / dt + ego,
                    q[0][5] - last[5],
                    (last[7] - q[0][7]) / dt + ego if last[6] and q[0][6] else 0.0,
                )
            )
            x.extend((last[2] - q[0][2]) / dt)
        return np.asarray(x, dtype="f8")


def departure_probability(x, model):
    z = np.atleast_2d(np.asarray(x, dtype="f8"))
    u = np.clip((z - model["center"]) / model["scale"], -4.0, 4.0)
    design = np.column_stack([np.ones(len(u)), u, np.minimum(2.0, np.maximum(u, 0.0))])
    logits = np.min(design @ model["w"].T, axis=1)
    return 1 / (1 + np.exp(-np.clip(logits, -60.0, 60.0)))


FILE = "queue-departure.safetensors"


class QueueDeparture:
    def __init__(self, path):
        from safetensors import safe_open

        self.camera = QueueCamera()
        with safe_open(path, framework="numpy") as source:
            if source.metadata().get("schema") != "close-windshield-motion-v1":
                raise ValueError("Unknown queue camera calibration")
            self.model = {k: source.get_tensor(k) for k in source.keys()}
        m = self.model
        if (
            not all(np.isfinite(z).all() for z in m.values())
            or np.min(m["scale"]) <= 0
            or m["w"].shape != (4, 1 + 2 * len(m["center"]))
            or not 0.0 < float(m["threshold"][0]) < 1
        ):
            raise ValueError("Invalid queue camera calibration")

    def update(self, now, bus, vision):
        f = self.camera.observe(now, bus, vision)
        if f is None or not 2.95 <= f[2] <= 4.7:
            return None
        p = float(departure_probability(f, self.model)[0])
        return round(p, 5) if p >= self.model["threshold"][0] else None

    def state(self):
        return [[t, i, v.tolist(), *extras] for t, i, v, *extras in self.camera.history]

    def restore(self, state):
        self.camera.history.clear()
        for t, i, v, *extras in state:
            self.camera.history.append((t, i, np.asarray(v, dtype="f8"), *extras))
