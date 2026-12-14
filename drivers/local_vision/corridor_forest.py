"""Portable quantile trees for camera-derived traffic clearance in the original ego frame."""
import numpy as np

H = np.array([0., .8, 1.6])


def predict_forest(x, model, key):
    shape = x.shape[:-1]
    x = np.asarray(x).reshape(-1, x.shape[-1])
    if not np.isfinite(x).all():
        raise ValueError("Unknown optical forest input")
    tree = model[key + "_nodes"]
    values = np.full(len(x), float(model[key + "_bias"].item()))
    row = np.arange(len(x))
    for t in tree:
        idx = np.zeros(len(x), dtype=int)
        while True:
            n = t[idx]
            active = n[:, 4] == 0
            if not active.any():
                break
            a = n[active]
            idx[active] = np.where(x[row[active], a[:, 0].astype(int)] <= a[:, 1],
                                   a[:, 2], a[:, 3]).astype(int)
        values += t[idx, 5]
    return values.reshape(shape)


def predict_strips(x, base, model, name):
    return np.clip(base + np.stack([predict_forest(x, model, f"{name}{i}") for i in range(3)], -1), 0., 36.)


def proposed_lead(lower, raw_gap, speed, closing, margin):
    # Project the conservative bounds onto one constant-speed lead envelope.
    # Positive speed credit must fit both the near and further forecast.
    lo = np.maximum(0., np.asarray(lower) - margin)
    gap = np.minimum(raw_gap, lo[..., 0])
    v = np.maximum(0., np.minimum((lo[..., 1] - gap)/.8, (lo[..., 2] - gap)/1.6))
    return gap, np.minimum(v, np.maximum(0., speed-closing) + 3.)
