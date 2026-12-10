"""Camera-derived inputs for forecasting a visually associated, moving same-lane leader."""

from math import isfinite
import numpy as np


def features(s):
    t = s["temporal"]
    v = s["vehicle"]
    r = s["road"]
    speed = v["wheelSpeedMps"]
    gap = t.get("frontGapM")
    closing = t.get("closingMps")
    if (
        gap is None
        or closing is None
        or not 1.5 < speed < 22
        or not 6 < gap < 65
        or v["gear"] != "D"
        or r.get("visibleCrosswalk")
        or r.get("merging")
        or r.get("occludedSides")
        or r.get("plannedStopLineAheadM") is not None
        or r["signalForOurApproach"] in ("red", "amber")
    ):
        return
    cars = []
    for b in s["nearbyRoadUsers"]:
        ev = b.get("evidence") or {}
        pos = b.get("bodyCenterM") or b["rightForwardM"]
        if (
            b["kind"] not in ("car", "truck", "bus")
            or b["relation"] != "ahead in lane"
            or not ev.get("motionMps")
            or ev.get("observationAgeS", 1) > 0.21
        ):
            continue
        offset = abs(b["rightForwardM"][1] - gap - 3.8)
        if abs(pos[0]) <= 2.5 and offset <= max(4.0, gap * 0.19):
            cars.append((offset, b))
    if not cars:
        return
    cars.sort(key=lambda z: z[0])
    diff, b = cars[0]
    e = b["evidence"]
    pos = b.get("bodyCenterM") or b["rightForwardM"]
    lx, lead = e["motionMps"]
    rates = []
    for a in t.get("recent", ()):
        g = a["gapM"]
        dt = a["secondsAgo"]
        if g is None or not 0.45 <= dt <= 2.3:
            continue
        rates.append((gap - g) / dt + 0.5 * (speed + a["speedMph"] * 0.44704))
    rates = np.clip(rates, -25, 40) if rates else []
    f = [
        max(0, speed - closing),
        speed,
        gap,
        closing,
        v["longitudinalAccelMps2"],
        abs(v["yawRateDegS"]),
        abs(v["rackDeg"]),
        lead,
        abs(lx),
        diff,
        abs(pos[0]),
        e.get("geometryWeight") or 0,
        e.get("weight") or 0,
        e.get("observedForS") or 0,
        min(20, e.get("exposures") or 0),
        e["observationAgeS"],
        len(b["views"]),
        len(cars),
        float(bool(b.get("conflictsWith"))),
        abs((b.get("bodyAxisDegMod180") or 0) + 90) % 180 - 90
        if b.get("bodyAxisDegMod180") is not None
        else 90,
        float(np.median(rates)) if len(rates) else 0.0,
        float(np.ptp(rates)) if len(rates) else 50.0,
        len(rates),
    ]
    if not all(map(isfinite, f)):
        raise ValueError("Nonfinite optical features")
    return np.asarray(f, dtype="f4")


FILE = "following-clearance.safetensors"


def expanded(x):
    return np.r_[
        x,
        x[7] - x[0],
        x[20] - x[0],
        x[7] - x[20],
        x[2] / max(x[1], 1),
        min(x[7], x[20]) - x[0],
    ]


class LeadClearance:
    """A lower speed and clearance estimate for an optional, separately swept following path."""

    def __init__(self, path):
        from safetensors.numpy import load_file

        with_data = load_file(str(path))
        self.cut, self.extra = with_data["settings"]
        self.models = []
        for name in ("confidence", "speed", "depth"):
            f, cut, child, value, bias = (
                with_data[f"{name}.{k}"]
                for k in ("feature", "cut", "child", "value", "bias")
            )
            if not (
                0 < f.shape[0] <= 128
                and 0 < f.shape[1] <= 128
                and f.shape == cut.shape == value.shape
                and child.shape == (*f.shape, 2)
                and np.isfinite(cut).all()
                and np.isfinite(value).all()
                and f.max() < 28
                and child.max() < f.shape[1]
            ):
                raise ValueError("Invalid following calibration")
            self.models.append((f, cut, child, value, float(bias[0])))
        if not (0.5 <= self.cut <= 1 and 0 <= self.extra <= 4):
            raise ValueError("Invalid calibration settings")

    @staticmethod
    def raw(model, x):
        f, cut, children, value, bias = model
        ids = np.arange(len(f))
        nodes = np.zeros(len(f), dtype=int)
        for _ in range(f.shape[1] + 1):
            ix = f[ids, nodes]
            on = ix >= 0
            if not np.any(on):
                return bias + float(value[ids, nodes].sum())
            right = x[np.maximum(ix, 0)] > cut[ids, nodes]
            dest = children[ids, nodes, right.astype(int)]
            if (dest[on] < 0).any():
                raise ValueError("Truncated following tree")
            nodes = np.where(on, dest, nodes)
        raise ValueError("Invalid following tree depth")

    def forecast(self, x):
        if x is None:
            return
        xx = expanded(x)
        from .cruise import following_target

        if not (
            x[7] > x[0] + 0.75
            and x[16] >= 2
            and abs(x[8]) < 1.6
            and x[4] < 5
            and x[13] >= 0.4
        ):
            return
        confidence = 1 / (1 + np.exp(-self.raw(self.models[0], xx)))
        if confidence < self.cut:
            return
        leader = max(0.0, min(x[0] + 2.0, x[7], self.raw(self.models[1], xx) - 0.5))
        gap = max(0.0, x[2] - max(0.0, self.raw(self.models[2], xx) + self.extra))
        nominal = following_target(17.8816, x[1], x[0], x[2])
        new = following_target(17.8816, x[1], leader, gap)
        if not (new > nominal + 0.35 and leader > x[0] + 0.65):
            return
        return {
            "gapM": float(gap),
            "leadMps": float(leader),
            "confidence": float(confidence),
            "maxGainMps": 0.8,
        }
