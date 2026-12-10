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


WEIGHTS = "onboard-odometry.safetensors"


class CalibratedGyro:
    def __init__(self, path):
        from safetensors import safe_open

        with safe_open(path, framework="numpy") as f:
            if f.metadata().get("scheme") != "wheel-gyro-sub-bin-v1":
                raise ValueError("Unknown onboard calibration")
            self.w = f.get_tensor("w")
            self.side_mode = int(f.get_tensor("sideMode")[0])
        if (
            self.w.shape != (12,)
            or not np.isfinite(self.w).all()
            or self.side_mode not in (0, 1, 2)
        ):
            raise ValueError("Invalid inertial calibration")

    def packet(self, pack, last_demand):
        b = np.array(
            [[s["wheelSpeedMps"], s["yawRateDegS"], s["rackDeg"]] for s in pack]
        )
        return b[:, 1] + decode(
            regressors(b[:, 0], b[:, 1], b[:, 2], last_demand), self.w
        )


def export(src, checkpoint):
    from safetensors.numpy import save_file

    with np.load(src, allow_pickle=False) as f:
        if str(f["scheme"]) != "wheel-gyro-sub-bin-v1":
            raise ValueError("Wrong fit")
        save_file(
            {k: f[k] for k in ("w", "sideMode")},
            str(checkpoint / WEIGHTS),
            metadata={"scheme": "wheel-gyro-sub-bin-v1"},
        )
        a = CalibratedGyro(checkpoint / WEIGHTS)
        np.testing.assert_array_equal(a.w, f["w"])
