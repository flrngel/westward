"""Identify a sedan lateral response from wheel and IMU samples only."""

from pathlib import Path
import json
import numpy as np
from scipy.optimize import least_squares
from decision_dataset import rows

dt = 1 / 60
front = 1.42
rear = 1.38
wb = 2.8


def series(root, seed):
    zs = []
    for c, sec in enumerate(
        json.load(open(root / str(seed) / "sections.json"))["segments"]
    ):
        side = 0
        records = []
        for r in rows(root / sec["directory"] / "drive.jsonl"):
            for b in r["samples"]:
                v = b["wheelSpeedMps"]
                w = np.deg2rad(b["yawRateDegS"])
                side += (b["lateralAccelMps2"] - v * w) * dt
                if abs(v) < 0.03:
                    side = 0
                records.append((v, w, side, np.deg2rad(b["rackDeg"] / 14.5)))
        zs.append(np.asarray(records))
    return zs


def step(args, v, w, u, rack):
    cf, cr, yawm, mu, v1, v2 = args
    gf = 9.81 * rear / wb * mu
    gr = 9.81 * front / wb * mu
    blend = np.clip((v - v1) / (v2 - v1), 0, 1)
    ry = v * np.tan(rack) / wb
    fy = (
        gf
        * np.tanh(cf * (rack - np.arctan2(u + front * w, np.maximum(0.03, v))) / gf)
        * np.cos(rack)
    )
    fr = gr * np.tanh(-cr * np.arctan2(u - rear * w, np.maximum(0.03, v)) / gr)
    return (1 - blend) * ry + blend * (w + dt * yawm * (front * fy - rear * fr)), (
        1 - blend
    ) * rear * ry + blend * (u + dt * (fy + fr - v * w))


def gather(zz, rng):
    old = []
    new = []
    for z in zz:
        a, b = z[:-1], z[1:]
        ids = np.flatnonzero(
            (b[:, 0] > 2) & (abs(b[:, 3]) > 0.0009) & (abs(b[:, 1] - a[:, 1]) < 0.12)
        )
        ids = rng.choice(ids, min(len(ids), 3500), replace=False)
        old.append(a[ids])
        new.append(b[ids])
    return np.concatenate(old), np.concatenate(new)


def validate(zs, params):
    aa = []
    bb = []
    ee = []
    rr = []
    for z in zs:
        ids = np.arange(0, len(z) - 181, 60)
        ids = ids[(z[ids, 0] > 2) & (abs(z[ids, 3]) > 0.0009)]
        n = len(ids)
        if not n:
            continue
        w, u = z[ids, 1].copy(), z[ids, 2].copy()
        poses = np.zeros((3, n, 3))
        for k in range(1, 181):
            a = z[ids + k]
            v, truew, trueu, rack = a.T
            w, u = step(params, v, w, u, rack)
            ideal = v * np.tan(rack) / wb
            for pose, W, U in zip(poses, (truew, w, ideal), (trueu, u, ideal * rear)):
                yaw = pose[:, 2] + W * dt / 2
                pose[:, 0] += dt * (v * np.sin(yaw) + U * np.cos(yaw))
                pose[:, 1] += dt * (v * np.cos(yaw) - U * np.sin(yaw))
                pose[:, 2] += W * dt
        aa.extend(np.linalg.norm(poses[1, :, :2] - poses[0, :, :2], axis=1))
        bb.extend(np.linalg.norm(poses[2, :, :2] - poses[0, :, :2], axis=1))
        ee.extend(np.rad2deg(abs(poses[1, :, 2] - poses[0, :, 2])))
        rr.extend(np.rad2deg(abs(poses[2, :, 2] - poses[0, :, 2])))
    return dict(
        examples=len(aa),
        modelMeters=float(np.mean(aa)),
        kinematicMeters=float(np.mean(bb)),
        modelP95=float(np.quantile(aa, 0.95)),
        kinematicP95=float(np.quantile(bb, 0.95)),
        modelHeadingDeg=float(np.mean(ee)),
        kinematicHeadingDeg=float(np.mean(rr)),
    )


def fit(root, output):
    rng = np.random.default_rng(31)
    zs = series(root, 8421)
    a, b = gather(zs, rng)

    def fun(p):
        w, u = step(p, b[:, 0], a[:, 1], a[:, 2], b[:, 3])
        return np.r_[3 * (w - b[:, 1]), u - b[:, 2]]

    best = least_squares(
        fun,
        [30, 35, 0.45, 0.75, 2.0, 7.0],
        bounds=([8, 8, 0.2, 0.4, 0.5, 5.0], [100, 100, 1.5, 1.4, 4.5, 12.0]),
        loss="soft_l1",
        f_scale=0.001,
    )
    assert best.success
    pars = best.x.tolist()
    val = validate(series(root, 17389), pars)
    test = validate(series(root, 29443), pars)
    result = dict(
        parameters=pars,
        trainingExamples=len(a),
        validation=val,
        test=test,
        passed=bool(
            test["modelP95"] < test["kinematicP95"]
            and test["modelMeters"] < 0.7 * test["kinematicMeters"]
        ),
    )
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    fit(a.root, a.report)
