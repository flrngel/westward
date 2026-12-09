"""Use predicted physical outcomes to decide when to apply a learned D1 residual."""

import hashlib

import numpy as np
from safetensors import safe_open

FILE = "commitment-outcomes.safetensors"
SCHEMA = "westward.d1-commitment-outcomes.v1"


class CommitmentOutcomes:
    def __init__(self, directory, residual):
        with safe_open(directory / FILE, framework="numpy") as f:
            meta = f.metadata()
            if (
                meta["schema"] != SCHEMA
                or meta["residual"] != hashlib.sha256(residual.read_bytes()).hexdigest()
            ):
                raise ValueError("Outcome estimator and D1 residual do not match")
            self.data = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118 -- safe_open exposes keys(), not iteration.
        m = self.data
        shape = m["feature"].shape
        if (
            len(shape) != 2
            or min(shape) <= 0
            or any(m[k].shape != shape for k in ("left", "right", "threshold"))
            or m["value"].shape != (*shape, 3)
            or m["criteria"].shape != (3,)
        ):
            raise ValueError("Invalid outcome forest dimensions")
        self.trees = np.arange(shape[0])

    def estimate(self, features):
        x = np.asarray(features, "f4")
        m = self.data
        nodes = np.zeros(len(self.trees), dtype="i4")
        for _ in range(int(m["depth"][0]) + 1):
            at = (self.trees, nodes)
            feature = m["feature"][at]
            live = feature >= 0
            if not live.any():
                return m["value"][at].mean(axis=0)
            left = x[np.maximum(feature, 0)] <= m["threshold"][at]
            nodes = np.where(live, np.where(left, m["left"][at], m["right"][at]), nodes)
        raise ValueError("Outcome forest exceeds its recorded depth")

    def choose(self, x, prior, candidate):
        before, after = np.argmax(prior), np.argmax(candidate)
        if before == after:
            return candidate
        risk, gain, preferred = self.estimate(x)
        risk_limit, minimum_gain, confidence = self.data["criteria"]
        if after == 1:
            accept = (
                risk <= risk_limit and gain >= minimum_gain and preferred >= confidence
            )
        else:
            accept = (risk > risk_limit or gain < 0) and preferred <= 1 - confidence
        return candidate if accept else prior
