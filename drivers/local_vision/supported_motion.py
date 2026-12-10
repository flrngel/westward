"""D1 maneuver readout with an explicit unmatched-demonstration outcome."""

import hashlib
import numpy as np
from safetensors import safe_open
from .sequence_preference import eligible, features
from .maneuver_features import WEIGHTS

FILE = "supported-motion.safetensors"


def rows(ns, h, s, p, m):
    return np.stack([features(n, h, s, v, m) for n, v in zip(ns, p, strict=True)])


def design(raw, m):
    return np.column_stack(
        [np.ones(len(raw)), np.clip((raw - m["mean"]) / m["scale"], -4.0, 4.0)]
    )


class SupportedMotion:
    def __init__(self, path=None, params=None):
        if params is None:
            with safe_open(path / FILE, framework="numpy") as f:
                if (
                    f.metadata().get("scheme") != "observed-wheel-support-v1"
                    or f.metadata()["parent"]
                    != hashlib.sha256((path / WEIGHTS).read_bytes()).hexdigest()
                ):
                    raise ValueError("Wrong camera encoder or parent answer slot")
                params = {k: f.get_tensor(k) for k in f.keys()}
        self.m = params
        if not (
            all(np.isfinite(v).all() for v in params.values())
            and params["w"].shape == (4, 1 + len(params["scale"]))
            and np.min(params["scale"]) > 0
            and np.min(params["spread"]) > 0
        ):
            raise ValueError("Malformed supported-motion readout")

    def assess(self, n, h, s, p):
        m = self.m
        x = design(rows(n, h, s, p, m), m)
        # Outcome zero represents no supported action. Its logit is the reference zero.
        z = np.column_stack([np.zeros(len(m["w"])), m["w"] @ x.T])
        z = np.exp(z - z.max(1, keepdims=True))
        z /= z.sum(1, keepdims=True)
        return z

    def predict(self, n, h, s, p):
        if not eligible(n) or s["road"].get("merging") or s["vehicle"]["gear"] != "D":
            return p
        z = self.assess(n, h, s, p)
        if np.min(1 - z[:, 0]) < self.m["minSupport"][0]:
            return p
        prior = np.log(np.maximum(p, 1e-9))
        scores = prior[None, :] + self.m["strength"][0] * np.log(
            np.maximum(z[:, 1:], 1e-12)
        )
        choice = np.argmax(scores, axis=1)
        if np.any(choice != choice[0]):
            return p
        j = int(choice[0])
        if (
            np.min(scores[:, j] - np.max(np.delete(scores, j, 1), axis=1))
            < self.m["margin"][0]
        ):
            return p
        logits = scores.mean(0)
        a = np.exp(logits - logits.max())
        return a / a.sum()
