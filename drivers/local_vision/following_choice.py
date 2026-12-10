"""A conditional native D1 readout for two physically checked longitudinal paths."""

from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

FILE = "following-choice.safetensors"


def enabled(names, state):
    return (
        "proceed" in names
        and "follow" in names
        and state["feasiblePaths"]["follow"].get("cameraVerifiedLeadMotion") is True
    )


def inputs(names, hidden, state, prior, center, basis):
    t = state["temporal"]
    v = state["vehicle"]
    paths = state["feasiblePaths"]
    h = np.asarray(hidden, dtype="f8")
    h = h / max(1e-9, np.linalg.norm(h))
    p, f = paths["proceed"], paths["follow"]
    i, j = names.index("proceed"), names.index("follow")
    odds = np.log(max(1e-8, prior[j]) / max(1e-8, prior[i]))
    return np.r_[
        (h - center) @ basis,
        v["wheelSpeedMps"],
        v["longitudinalAccelMps2"],
        v["throttle"],
        v["brake"],
        t["closingMps"],
        t["frontGapM"],
        f["targetMph"] - v["speedMph"],
        f["targetMph"] - p["targetMph"],
        f["inThreeSecondsM"][1] - p["inThreeSecondsM"][1],
        np.clip(odds, -8, 8),
    ]


class FollowingChoice:
    def __init__(self, path, arrays=None):
        self.a = load_file(str(Path(path) / FILE)) if arrays is None else arrays
        a = self.a
        d = a["basis"].shape[1] + 10
        if not (
            a["center"].reshape(-1, 1).shape[0] == a["basis"].shape[0]
            and a["mean"].shape == a["scale"].shape == (d,)
            and a["w"].shape == (d + 1,)
            and (a["scale"] > 0).all()
            and all(np.isfinite(q).all() for q in a.values())
        ):
            raise ValueError("Invalid D1 following readout")

    def predict(self, names, hidden, state, prob):
        if not enabled(names, state) or names[int(np.argmax(prob))] not in (
            "proceed",
            "follow",
        ):
            return prob
        a = self.a
        x = inputs(names, hidden, state, prob, a["center"], a["basis"])
        z = np.r_[1.0, np.clip((x - a["mean"]) / a["scale"], -4.0, 4.0)]
        score = float(z @ a["w"])
        if abs(score) < float(a["margin"][0]):
            return prob
        i, j = names.index("proceed"), names.index("follow")
        p = np.asarray(prob, dtype="f8").copy()
        mass = p[i] + p[j]
        q = 1.0 / (1.0 + np.exp(-np.clip(score, -25, 25)))
        p[i], p[j] = mass * (1.0 - q), mass * q
        if names[int(np.argmax(p))] not in ("proceed", "follow"):
            return prob
        return p
