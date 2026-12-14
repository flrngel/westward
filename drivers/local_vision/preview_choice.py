"""D1 answer-slot readout for selecting a checked, learned speed profile."""

import numpy as np
from safetensors.numpy import load_file

FILE = "lane-preview-choice.safetensors"
NAME = "track_lane"


def vector(names, h, s, p, center, basis):
    j = names.index(NAME)
    old = max((i for i in range(len(names)) if i != j), key=lambda i: p[i])
    paths = s["feasiblePaths"]
    q = paths[NAME]
    ref = paths[names[old]]
    v = s["vehicle"]
    hist = s["temporal"]
    u = np.asarray(h, dtype="f8")
    u = u / max(1e-9, np.linalg.norm(u))
    odds = float(np.clip(np.log(max(1e-8, p[j]) / max(1e-8, p[old])), -12, 12))
    a = np.array(q["previewSpeedsMph"]) * 0.44704
    return np.r_[
        (u - center) @ basis,
        odds,
        v["wheelSpeedMps"],
        v["longitudinalAccelMps2"],
        v["rackDeg"],
        v["yawRateDegS"],
        v["throttle"],
        v["brake"],
        v["pitchDeg"],
        min(65, hist["frontGapM"] if hist["frontGapM"] is not None else 65),
        hist["closingMps"] or 0,
        *(a - v["wheelSpeedMps"]),
        q["inThreeSecondsM"][0],
        q["inThreeSecondsM"][1] - ref["inThreeSecondsM"][1],
        q["targetMph"] - ref["targetMph"],
        float(names[old] == "yield"),
        float(names[old] == "creep"),
        float(names[old] == "slow_for_traffic"),
        min(3, len(s["nearbyRoadUsers"])),
        min(4, hist.get("intentAgeS") or 0),
    ]


class PreviewChoice:
    def __init__(self, path=None, params=None):
        self.a = load_file(str(path / FILE)) if params is None else params
        a = self.a
        if not (
            all(np.isfinite(v).all() for v in a.values())
            and np.all(a["scale"] > 0)
            and a["basis"].shape[0] == len(a["center"])
            and len(a["mean"]) + 1 == len(a["w"])
            and a["mean"].shape == a["scale"].shape
        ):
            raise ValueError("Invalid native preview readout")

    def predict(self, names, h, s, p):
        if NAME not in names:
            return p
        a = self.a
        j = names.index(NAME)
        if "onlyIntermediate" in a and not s["feasiblePaths"][NAME].get("paceRange"):
            return p
        if not s["feasiblePaths"][NAME].get("brakingFallback") or len(names) < 2:
            return p
        x = vector(names, h, s, p, a["center"], a["basis"])
        d = a["basis"].shape[1]
        score = float(np.r_[1.0, np.clip((x - a["mean"]) / a["scale"], -4, 4)] @ a["w"])
        logit = (1 - a["mix"][0]) * x[d] + a["mix"][0] * score
        result = np.asarray(p, dtype="f8").copy()
        result[j] = max(result[i] for i in range(len(names)) if i != j) * np.exp(
            np.clip(logit, -16, 16)
        )
        return result / result.sum()
