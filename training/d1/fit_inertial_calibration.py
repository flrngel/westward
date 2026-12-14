"""Learn sub-bin gyro corrections from detached unscored motion, then integrate the whole route."""

import argparse, json
from pathlib import Path
import numpy as np
from demonstration_seeds import splits
from drivers.local_vision.inertial_calibration import regressors, decode, FILE, HALF_BIN
from teacher_queue_returns import sha


def load(data, tapes, seed):
    with np.load(data / f"{seed}.npz", allow_pickle=False) as ground:
        truth = ground["truth"]
        source = str(ground["source"])
    tape = tapes / f"{seed}-source.jsonl"
    if source != sha(tape):
        raise ValueError("Training inputs and detached poses have different origins")
    v = []
    prev = 0.0
    with tape.open() as ff:
        for l in ff:
            r = json.loads(l)
            if r["frame"] >= (len(truth) - 1) * 60 + 12:
                break
            for b in r["bus"]:
                v.append(
                    (
                        b["wheelSpeedMps"],
                        b["yawRateDegS"],
                        b["lateralAccelMps2"],
                        b["rackDeg"],
                        prev,
                    )
                )
            prev = 450.0 * r["command"]["steer"]
    b = np.array(v[1:])
    if b.shape != (60 * (len(truth) - 1), 5):
        raise ValueError("Not exactly 60 physical intervals per second")
    print("loaded", seed, len(b), flush=True)
    x = regressors(b[:, 0], b[:, 1], b[:, 3], b[:, 4])
    # Angular displacement labels span one entire physical second. They do not expose a pose at deployment.
    dr = np.rad2deg(np.diff(truth[:, 2])) - b[:, 1].reshape(-1, 60).mean(1)
    return b, x, truth, dr / HALF_BIN


def fit(groups, reg):
    xs = []
    ys = []
    for b, x, t, y in groups:
        z = x.reshape(-1, 60, x.shape[-1]).mean(1)
        for k, mass in [(1, 0.60), (10, 0.25), (60, 0.15)]:
            n = len(y) // k * k
            a = z[:n].reshape(-1, k, z.shape[1]).mean(1)
            u = y[:n].reshape(-1, k).mean(1)
            good = (np.max(np.abs(a), axis=1) > 0.001) & (np.abs(u) < 1.05)
            if not good.any():
                continue
            w = (mass / good.sum()) ** 0.5
            xs.append(a[good] * w)
            ys.append(u[good] * w)
    x = np.vstack(xs)
    y = np.concatenate(ys)
    return np.linalg.solve(x.T @ x + reg * np.eye(x.shape[1]), x.T @ y)


def evaluate(g, w, side_mode):
    b, x, truth, _ = g
    v, yaw, acc, rack, _ = b.T
    ww = np.deg2rad(yaw + decode(x, w))
    h = np.cumsum(ww) / 60
    mid = h - 0.5 * ww / 60
    # At parking speed the rear wheel supplies a no-slip rolling constraint.
    # At higher speed only correct side-rate integration when the car is driving straight.
    sides = np.empty(len(v))
    side = 0.0
    for i, (sp, rate) in enumerate(zip(v, ww)):
        side += (acc[i] - sp * rate) / 60
        if abs(sp) < 0.03:
            side = 0
        if side_mode and 0.03 <= sp < 2.99:
            side = 1.38 * rate
        if (
            side_mode == 2
            and sp > 2.99
            and abs(rate) < 0.015
            and abs(rack[i]) < 2.5
            and abs(acc[i]) < 0.2
        ):
            side += 0.10 * (1.38 * rate - side)
        sides[i] = side
    xx = np.cumsum(np.sin(mid) * v + np.cos(mid) * sides) / 60
    zz = np.cumsum(np.cos(mid) * v - np.sin(mid) * sides) / 60
    e = np.hypot(truth[1:, 0] - xx[59::60], truth[1:, 1] - zz[59::60])
    hd = np.abs(np.rad2deg(h[59::60] - truth[1:, 2]))
    return dict(
        mean=float(e.mean()),
        p95=float(np.quantile(e, 0.95)),
        end=float(e[-1]),
        headingP95Deg=float(np.quantile(hd, 0.95)),
    )


def run(data, tapes, out):
    ds = {s: load(data, tapes, s) for v in splits(True).values() for s in v}
    out.mkdir(parents=True, exist_ok=True)
    tr, va, te = (splits(True)[k] for k in ("train", "validation", "test"))
    zero = np.zeros(ds[tr[0]][1].shape[1])
    base = {s: evaluate(g, zero, 0) for s, g in ds.items()}
    candidates = []
    best = None
    for reg in (0.0001, 0.001, 0.01, 0.04):
        w = fit([ds[s] for s in tr], reg)
        for mode in (0, 1, 2):
            # Select on independent validation, with equal weight per training route in the robustness check.
            vals = {s: evaluate(ds[s], w, mode) for s in (*tr, *va)}
            metric = lambda s: vals[s]["p95"] / max(0.5, base[s]["p95"])
            score = np.mean([metric(s) for s in va]) + 0.5 * np.mean(
                [metric(s) for s in tr]
            )
            candidates.append(dict(reg=reg, mode=mode, measured=vals))
            if (
                max(metric(s) for s in tr) < 1.15
                and all(metric(s) < 1 for s in va)
                and (best is None or score < best[0])
            ):
                best = score, w, reg, mode
    rep = dict(baseline=base, candidates=candidates, passed=False)
    if best is not None:
        _, w, reg, mode = best
        q = {s: evaluate(ds[s], w, mode) for s in te}
        rep.update(
            selected=[reg, mode],
            test=q,
            passed=all(
                q[s]["p95"] < base[s]["p95"] and q[s]["mean"] < base[s]["mean"]
                for s in te
            ),
        )
        np.savez(
            out / FILE, w=w, sideMode=np.array([mode]), scheme="wheel-gyro-sub-bin-v1"
        )
        with np.load(out / FILE) as f:
            np.testing.assert_array_equal(f["w"], w)
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print(rep.get("selected"), rep["passed"], rep.get("test"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "tapes", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
