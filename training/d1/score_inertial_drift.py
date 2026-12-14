"""Attribute camera-to-route errors to wheel integration, visual map registration or true lane offset."""

import argparse, gzip, json, math
from pathlib import Path
import numpy as np
from capture_demonstration_bus import integrate
from demonstration_seeds import SEEDS
from teacher_queue_returns import sha


def summary(values):
    v = np.asarray(values)
    return dict(
        n=len(v),
        mean=float(v.mean()),
        p95=float(np.quantile(v, 0.95)),
        maximum=float(v.max()),
    )


def run(data, tapes, cams, out, seed):
    if seed not in SEEDS:
        raise ValueError("Scored traffic excluded")
    cap = cams / str(seed)
    plan = json.loads((data / f"{seed}-itinerary.json").read_text())
    path = np.array([p[:3] for p in plan["points"]])
    with np.load(data / f"{seed}.npz", allow_pickle=False) as src:
        frames, truth = src["frames"], src["truth"]
        stamp = str(src["source"])
    tape = tapes / f"{seed}-source.jsonl"
    if (
        stamp != sha(tape)
        or stamp != json.loads((cap / "complete.json").read_text())["source"]
    ):
        raise ValueError("Unlike trips")
    ii = {int(fr): i for i, fr in enumerate(frames)}
    raw = np.zeros_like(truth)
    p = (0.0, 0.0, 0.0, 0.0)
    for l in tape.open():
        q = json.loads(l)
        fr = q["frame"]
        p = integrate(p, q["bus"])
        if fr in ii:
            raw[ii[fr]] = p[:3]
    errs = np.linalg.norm(raw[:, :2] - truth[:, :2], axis=1)
    records = []
    for l in gzip.open(cap / "camera-choices.jsonl.gz", "rt"):
        c = json.loads(l)
        fr = c["frame"]
        if fr not in ii:
            continue
        nav = c["observation"]["routeEstimate"]
        s = nav["stationM"]
        speed = c["state"]["vehicle"]["wheelSpeedMps"]
        look = min(13.0, max(5.0, 4.2 + 0.52 * speed))
        i = ii[fr]
        h = raw[i, 2]
        wp = np.array([np.interp(s + look, path[:, 0], path[:, k]) for k in (1, 2)])
        x = wp - np.array(
            [
                nav["rightM"] * math.cos(h) + nav["aheadM"] * math.sin(h),
                -nav["rightM"] * math.sin(h) + nav["aheadM"] * math.cos(h),
            ]
        )
        # Project onto local line segments for the detached metric only.
        a = max(0, int(np.searchsorted(path[:, 0], s - 60)) - 1)
        b = min(len(path), np.searchsorted(path[:, 0], s + 60) + 1)
        pts = path[a:b, 1:3]
        delta = np.diff(pts, axis=0)

        def lateral(v):
            u = np.clip(
                np.sum((v - pts[:-1]) * delta, axis=1)
                / np.maximum(1e-8, np.sum(delta**2, axis=1)),
                0,
                1,
            )
            return float(
                np.min(np.linalg.norm(pts[:-1] + u[:, None] * delta - v, axis=1))
            )

        if abs(lateral(x) - nav["crossTrackM"]) > 0.05:
            continue
        rr = dict(
            frame=fr,
            rawError=float(errs[i]),
            registeredError=float(np.linalg.norm(x - truth[i, :2])),
            actualCrossTrackM=lateral(truth[i, :2]),
            rawCrossTrackM=lateral(raw[i, :2]),
            registeredCrossTrackM=nav["crossTrackM"],
            speedMps=speed,
            onlyYield=list(c["state"]["feasiblePaths"]) == ["yield"],
        )
        records.append(rr)
    if not records:
        raise ValueError("No synchronized physical and camera exposures")
    report = dict(
        seed=seed,
        rawPoseErrorM=summary(errs),
        headingErrorDeg=summary(np.abs(np.rad2deg(np.unwrap(raw[:, 2] - truth[:, 2])))),
        cameraRegisteredErrorM=summary([r["registeredError"] for r in records]),
        source=stamp,
    )
    for key in ("rawCrossTrackM", "registeredCrossTrackM"):
        report[key] = dict(
            falseUncertain=sum(
                r[key] > 6 and r["actualCrossTrackM"] < 5 for r in records
            ),
            keptUncertain=sum(
                r[key] > 6 and r["actualCrossTrackM"] >= 6 for r in records
            ),
            missedUncertain=sum(
                r[key] < 5 and r["actualCrossTrackM"] >= 6 for r in records
            ),
        )
    out.mkdir(exist_ok=True, parents=True)
    (out / f"{seed}.json").write_text(json.dumps(report, indent=2))
    with (out / f"{seed}-photos.jsonl").open("w") as f:
        for r in records:
            print(json.dumps(r), file=f)
    print(seed, report, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "tapes", "cams", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--seed", type=int, required=True)
    run(**vars(ap.parse_args()))
