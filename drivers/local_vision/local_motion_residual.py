"""Correct a wheel forecast near measured student states with comparable physical context."""

import numpy as np


def context(s):
    v, t, road = s["vehicle"], s["temporal"], s["road"]
    g = t.get("frontGapM")
    stop = road.get("plannedStopLineAheadM")
    paths = s["feasiblePaths"]
    return np.array(
        [
            max(0, v["wheelSpeedMps"]) / 5,
            v["longitudinalAccelMps2"] / 2,
            3 * v["brake"],
            3 * v["throttle"],
            abs(v["yawRateDegS"]) / 10,
            min(45, g if g is not None else 45) / 12,
            np.clip(t.get("closingMps") or 0, -10, 10) / 4,
            v["pitchDeg"] / 4,
            min(70, stop if stop is not None else 70) / 22,
            float(road["visibleCrosswalk"]),
            1.5 * (road["signalForOurApproach"] in ("red", "amber")),
            max(p["targetMph"] for p in paths.values()) * 0.44704 / 6,
            float(bool(road["constraint"])),
            len(paths) / 3,
        ],
        dtype="f8",
    )


class LocalMotionResidual:
    keys = (
        "wheel.expertContexts",
        "wheel.studentContexts",
        "wheel.studentErrors",
        "wheel.localParameters",
    )

    def __init__(self, values):
        self.teacher, self.student, self.errors, self.params = (
            values[k] for k in self.keys
        )
        if (
            self.teacher.ndim != 2
            or self.teacher.shape[1] != 14
            or not 1 <= len(self.teacher) <= 4096
            or self.student.ndim != 2
            or self.student.shape[1] != 14
            or not 1 <= len(self.student) <= 2048
            or self.errors.shape != (len(self.student), 2)
            or self.params.shape != (3,)
            or not np.all(self.params > 0)
            or not all(
                np.isfinite(v).all()
                for v in (self.teacher, self.student, self.errors, self.params)
            )
        ):
            raise ValueError("Invalid local motion measurements")

    def adjust(self, state, base):
        x = context(state)
        bandwidth, penalty, prior = self.params

        def similarity(bank):
            return np.exp(-0.5 * np.sum((bank - x) ** 2, axis=1) / bandwidth**2)

        k = similarity(self.student)
        denominator = (
            k.sum() + penalty * len(k) * similarity(self.teacher).mean() + prior
        )
        return np.maximum(0, base + k @ self.errors / denominator)
