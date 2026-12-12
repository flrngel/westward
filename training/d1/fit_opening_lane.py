"""Estimate a one-sided error allowance for early adjacent-lane sweeps."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS, paired_tape
from fit_queue_tracking import export
from label_body_motion import transform
from measure_corridor import SECTIONS, TEACHERS

from drivers.local_vision import opening_lane


def collect(root, seed, native):
    src, truth = paired_tape(root, seed, native)
    history = []
    with src.open() if native else gzip.open(src) as f:
        for r in map(json.loads, f):
            fr = r["observationFrame" if native else "frame"]
            s = r["roadScene" if native else "scene"]
            v = r["observation"]["vehicle"]["wheelSpeedMps"]
            if not 2 < v <= 16 or s["crosswalk"] or s["laneOffsetFromItineraryM"]:
                history = []
                continue
            actors = [{**a, "footprint": a.get("observedFootprint", a["footprint"])} for a in s["actors"]]
            history, rates = opening_lane.observe(actors, s["lane"], v, history, fr / 60)
            if not rates or fr not in truth or fr + 60 not in truth:
                continue
            for a in actors:
                if a["id"] not in rates:
                    continue
                b = a["footprint"]
                obs, physical = truth[fr]
                poses = sorted(
                    (np.linalg.norm(transform(q, obs)[:2] - b["center"]), k)
                    for k, q in physical.items()
                    if q[1] in ("car", "truck", "bus", "van")
                    and abs(q[2] - obs[0]) < 41
                    and abs(q[3] - obs[1]) < 41
                )
                target = None
                if poses and poses[0][0] < 2.2 and (len(poses) == 1 or poses[1][0] - poses[0][0] > 1):
                    k = poses[0][1]
                    z0 = transform(physical[k], obs)[1]
                    if all(k in truth[fr + j][1] for j in (24, 36, 60)):
                        target = min(
                            (transform(truth[fr + j][1][k], obs)[1] - z0) * 60 / j - v for j in (24, 36, 60)
                        )
                yield {"frame": fr, "id": a["id"], "rate": rates[a["id"]], "physical": target}


def train(root, parent, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = {
        str(k) + ("n" if n else "t"): list(collect(root, k, n))
        for k, n in [
            *((k, False) for k in TEACHERS),
            *((k, True) for k in (11003, *SECTIONS, *DEPTH_SECTIONS)),
        ]
    }
    # Fit on instructor traffic and the original independent full D1 trip.
    # Test traffic and every short native departure stay outside the fit.
    fit = [str(k) + "t" for k in TEACHERS[:4]] + ["11003n"]
    errors = [r["rate"] - r["physical"] for k in fit for r in groups[k] if r["physical"] is not None]
    if len(errors) < 50:
        raise ValueError("Insufficient observed vehicles")
    reserve = float(np.quantile(errors, 0.975, method="higher"))

    def grade(rows):
        selected = [r for r in rows if r["rate"] > reserve + 2]
        observed = [r for r in selected if r["physical"] is not None]
        return {
            "frames": len(rows),
            "selected": len(selected),
            "unmatched": len(selected) - len(observed),
            "notOpening": sum(int(r["physical"] <= 0) for r in observed),
        }

    scores = {k: grade(v) for k, v in groups.items()}
    good = (
        0 < reserve < 10
        and all(not q["notOpening"] for q in scores.values())
        and sum(q["selected"] - q["unmatched"] for k, q in scores.items() if k not in fit) > 30
    )
    if good:
        export(parent, out, reserve, module=opening_lane, key="reserve")
    report = {"passed": good, "fit": fit, "reserve": reserve, "scores": scores}
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        p.add_argument(name, type=Path)
    train(**vars(p.parse_args()))
