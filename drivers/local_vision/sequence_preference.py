"""Native D1 readout trained on persistent maneuver controls along real teacher motion."""

import hashlib
import numpy as np
from safetensors import safe_open
from .action_values import NAMES
from .maneuver_features import WEIGHTS


FILE = "sequence-preference.safetensors"


def eligible(names):
    return len(names) >= 2 and "yield" in names and set(names) <= set(NAMES)


def features(n, h, s, p, m):
    u = np.asarray(h, "f8")
    u = u / max(1e-10, np.linalg.norm(u))
    latent = (u - m["center"]) @ m["basis"] / m["spread"]
    z = s["feasiblePaths"][n]
    v = s["vehicle"]
    road = s["road"]
    hist = s["temporal"]
    speed = v["wheelSpeedMps"]
    gap = hist["frontGapM"]
    closing = hist["closingMps"]
    target = z["targetMph"] * 0.44704
    group = np.array(
        [
            n == "yield",
            n == "creep",
            n == "proceed",
            n.startswith("approach"),
            n in ("follow", "slow_for_traffic"),
        ]
    )
    controls = np.array(
        [
            1.0,
            speed,
            v["longitudinalAccelMps2"],
            v["throttle"],
            v["brake"],
            v["pitchDeg"],
            min(65, gap if gap is not None else 65),
            closing or 0.0,
            gap is not None,
            bool(road["constraint"]),
            road["signalForOurApproach"] == "green",
            road["signalForOurApproach"] in ("red", "amber"),
            bool(road["visibleCrosswalk"]),
            bool(road["occludedSides"]),
            hist.get("previousManeuver") == n,
        ]
    )
    # No location, elapsed trip time, teacher controls or future traffic enters the readout.
    return np.r_[
        np.outer(group, np.r_[controls, latent]).ravel(),
        target - speed,
        z["inThreeSecondsM"][1] - 3 * speed,
        abs(z["inThreeSecondsM"][0]),
        np.log(max(1e-8, float(p))),
        group * (target - speed),
    ]


class SequencePreference:
    def __init__(self, path=None, params=None):
        if params is None:
            with safe_open(path / FILE, framework="numpy") as f:
                tag = f.metadata()
                if (
                    tag.get("scheme") != "actual-actuator-sequence-v1"
                    or tag["parent"]
                    != hashlib.sha256((path / WEIGHTS).read_bytes()).hexdigest()
                ):
                    raise ValueError("Different parent D1 answer slot")
                self.m = {k: f.get_tensor(k) for k in f.keys()}
        else:
            self.m = params
        m = self.m
        if not (
            all(np.isfinite(v).all() for v in m.values())
            and np.min(m["scale"]) > 0
            and np.min(m["spread"]) > 0
            and m["w"].ndim == 2
            and m["w"].shape[1] == len(m["scale"]) == len(m["mean"])
            and m["basis"].shape == (len(m["center"]), len(m["spread"]))
        ):
            raise ValueError("Invalid sequence readout")

    def predict(self, names, h, s, p):
        if (
            not eligible(names)
            or s["road"].get("merging")
            or s["vehicle"]["gear"] != "D"
        ):
            return p
        m = self.m
        raw = np.stack([features(n, h, s, v, m) for n, v in zip(names, p, strict=True)])
        x = np.clip((raw - m["mean"]) / m["scale"], -5, 5)
        prior = np.log(np.maximum(1e-9, p))
        scores = prior[None, :] + m["strength"][0] * (m["w"] @ x.T)
        j = np.argmax(scores, axis=1)
        # A change requires agreement after omitting each separate training commute.
        if np.any(j != j[0]):
            return p
        best = int(j[0])
        if (
            best != int(np.argmax(prior))
            and np.min(
                scores[:, best] - np.max(np.delete(scores, best, axis=1), axis=1)
            )
            < m["margin"][0]
        ):
            return p
        score = scores.mean(0)
        y = np.exp(score - score.max())
        return y / y.sum()
