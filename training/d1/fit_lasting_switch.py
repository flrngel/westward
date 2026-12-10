"""Fit both the receiving-lane risk and the sign of the realized short and long advantage."""

import argparse, hashlib, json, shutil
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from safetensors.numpy import save_file
from demonstrated_choices import extract
from fit_lane_decisions import assemble
from lasting_lane_fit import attach, evaluate, eligible
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.lane_decisions import FILE, predict
from drivers.local_vision.lasting_switch import SCHEMA, observation, validate


def train(corpus, data, receipts, ref, out):
    out.mkdir(exist_ok=True, parents=True)
    prior = ManeuverAdapter(ref)
    rows = {k: assemble(seq, prior) for k, seq in extract(corpus, data).items()}
    long = attach(rows, receipts)
    hh = np.stack(
        [r[1] / max(1e-9, np.linalg.norm(r[1])) for r in rows["train"]]
    ).astype("f8")
    center = hh.mean(0)
    _, _, vt = np.linalg.svd(hh - center, full_matrices=False)
    basis = vt[:4].T
    m = dict(
        center=center,
        basis=basis,
        spread=np.maximum(0.0001, ((hh - center) @ basis).std(0)),
    )
    by = {r[-1]: r[-2] for r in long["train"]}
    x = []
    yt = []
    seed = []
    site = []
    wt = []
    for n, h, s, p, ys, loc in rows["train"]:
        for side, a in ys.items():
            b = by.get(loc, {}).get(side)
            if not b:
                continue
            arms = [a, b]
            bad = [any(not q[k]["valid"] for q in arms) for k in ("shift", "keep")]
            harmed = [any(q[k]["incident"] for q in arms) for k in ("shift", "keep")]
            val = np.nan
            weight = 1.0
            if not any(bad):
                # A lasting time gain matters, but a gain that reverses over the shorter
                # interval is uncertain supervision. Negative is the reciprocal keep advantage.
                sv = a["delta"]
                lv = b["seconds"]
                if sv * lv >= 0 and (abs(sv) > 3 or abs(lv) > 0.8):
                    val = float(sv + lv > 0)
                    weight = 1 + min(2.0, 0.3 * abs(lv) + abs(sv) / 25)
            elif harmed[0] and not bad[1]:
                val = 0.0
                weight = 3.5
            elif harmed[1] and not bad[0]:
                val = 1.0
                weight = 3.5
            x.append(observation(side, s, h, p, n, m))
            yt.append([val, *map(float, bad)])
            seed.append(loc[0])
            site.append(loc[:2])
            wt.append(weight)
    x = np.stack(x)
    yt = np.array(yt)
    seed = np.array(seed)
    freq = Counter(site)
    w = np.array([1 / np.sqrt(freq[k]) for k in site])
    m["mean"] = x.mean(0)
    m["scale"] = np.maximum(x.std(0), 0.24)
    xx = np.c_[np.ones(len(x)), np.clip((x - m["mean"]) / m["scale"], -4, 4)]
    report = dict(
        trainRows=len(x),
        signed=int(np.isfinite(yt[:, 0]).sum()),
        trainingSeeds=sorted(map(int, set(seed))),
        passed=False,
        validation=[],
    )
    best = None
    for reg in (0.07, 0.32, 0.9):
        ws = []
        for omit in sorted(set(seed)):
            cols = []
            for j in range(3):
                mask = (seed != omit) & np.isfinite(yt[:, j])
                z, y = xx[mask], yt[mask, j]
                weight = w[mask] * (np.array(wt)[mask] if j == 0 else 1)
                weight = weight / weight.sum()

                def loss(th):
                    f = z @ th
                    rg = np.r_[0.0, th[1:]] * reg
                    return weight @ (
                        np.logaddexp(0.0, f) - y * f
                    ) + 0.5 * rg @ th, z.T @ (weight * (expit(f) - y)) + rg

                res = minimize(loss, np.zeros(xx.shape[1]), jac=True, method="L-BFGS-B")
                if not res.success:
                    raise ValueError(res.message)
                cols.append(res.x)
            ws.append(np.stack(cols, axis=1))
        m["switchWeights"] = np.stack(ws)
        for risk in (0.15, 0.29, 0.46):
            for th in (0.52, 0.62, 0.72, 0.80):
                m["limits"] = np.array([risk, th, th + 0.01])
                zz = dict(
                    short=evaluate(rows["validation"], m),
                    long=evaluate(long["validation"], m, True),
                )
                report["validation"].append([reg, risk, th, zz])
                key = (zz["long"]["seconds"], zz["short"]["metres"])
                if eligible(zz) and (best is None or key > best[0]):
                    best = (key, [reg, risk, th], {k: v.copy() for k, v in m.items()})
    if best:
        _, cfg, m = best
        validate(m)
        zz = dict(short=evaluate(rows["test"], m), long=evaluate(long["test"], m, True))
        report.update(selected=cfg, test=zz, passed=eligible(zz))
        ck = out / "checkpoint"
        ck.mkdir(exist_ok=True)
        shutil.copyfile(ref / WEIGHTS, ck / WEIGHTS)
        save_file(
            {k: np.ascontiguousarray(v, "f8") for k, v in m.items()},
            ck / FILE,
            metadata={
                "schema": SCHEMA,
                "parent": hashlib.sha256((ck / WEIGHTS).read_bytes()).hexdigest(),
            },
        )
        re = ManeuverAdapter(ck)
        count = 0
        for rs in rows.values():
            for n, h, s, p, _, _ in rs:
                np.testing.assert_allclose(
                    re.lanes.predict(n, h, s, p),
                    predict(n, h, s, p, m),
                    rtol=0,
                    atol=1e-10,
                )
                count += 1
        report["verifiedAfterReload"] = count
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "data", "receipts", "ref", "out"):
        pa.add_argument(k, type=Path)
    train(**vars(pa.parse_args()))
