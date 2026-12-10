"""Bounded yaw-rate refinement from wheel geometry and independent gyro measurements."""

import numpy as np

HALF_BIN = 0.0025  # deg/s, half the instrument's stated quantization interval
FILE = "inertial-calibration.npz"


def regressors(v, yaw, rack, demand):
    # A known steering request can refine rack quantization only while the two readings agree.
    precise = np.where(np.abs(demand - rack) <= 0.05001, demand, rack)
    cols = []
    for steering in (rack, precise):
        geo = np.rad2deg(v * np.tan(np.deg2rad(steering / 14.5)) / 2.8)
        ks = (0.0, 0.0015, 0.004, 0.009, 0.017)
        for k in ks:
            nominal = geo / (1 + k * v * v)
            e = (nominal - yaw) / HALF_BIN
            # Reject a kinematic prediction when the tire response disagrees with the gyro.
            f = np.clip(e, -1.0, 1.0) / (1 + np.maximum(0.0, np.abs(e) - 1.0) / 3.0)
            if k == 0:
                cols.extend([f * (v < 3), f * (v >= 3)])
            else:
                cols.append(f * (v >= 3))
    return np.stack(cols, axis=-1) * (np.abs(v) > 0.03)[..., None]


def decode(x, w):
    return np.clip(x @ w, -1.0, 1.0) * HALF_BIN
