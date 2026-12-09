"""Gather paired native decision contexts without selecting labels or physical outcomes."""

from pathlib import Path
from collections import defaultdict
import os, math, json, numpy as np
from decision_dataset import rows
import sys

d, o = map(Path, sys.argv[1:])
o.mkdir(exist_ok=True, parents=True)


def run():
    jobs = []
    for seed in (8421, 17389, 29443):
        groups = defaultdict(list)
        for k, seg in enumerate(
            json.load(open(d / str(seed) / "sections.json"))["segments"]
        ):
            p = d / seg["directory"]
            records = {
                e["startFrame"]: e
                for e in rows(p / "episodes/events.jsonl")
                if e["authority"] == "model"
                and tuple(e["feasible"])
                in (
                    ("yield", "proceed"),
                    ("yield", "creep"),
                    ("yield", "approach_stop"),
                    ("yield", "approach_junction"),
                    ("yield", "slow_for_traffic"),
                )
            }
            for r in rows(p / "drive.jsonl"):
                t = r["observationFrame"]
                if t not in records or seed == 8421 and k == 0 and t >= 23760:
                    continue
                e = records[t]
                s = r["roadScene"]
                v = r["observation"]["vehicle"]["wheelSpeedMps"]
                vi = r["observation"]["vision"]
                g = vi["frontGapM"]
                st = r["observation"]["routeEstimate"]["stationM"]
                if (
                    v < -0.01
                    or v > 6.5
                    or r["observation"]["vehicle"]["gear"] != "D"
                    or abs(s.get("laneOffsetFromItineraryM", 0)) > 0.7
                    or not s["lane"]
                ):
                    continue
                act = e["feasible"][1]
                a = next(
                    (z for z in s["plans"] if z["allowed"] and z["name"] == act), None
                )
                if (
                    not a
                    or not a["path"]
                    or a.get("turnApexAheadM") is not None
                    or a["targetMps"] < 0.72
                ):
                    continue
                # Pure-pursuit controller requires a front-facing unambiguous lane. No reverse or turning shortcuts.
                path = a["path"]
                zs = [p[1] for p in path]
                if (
                    any(y <= x for x, y in zip(zs, zs[1:]))
                    or max(abs(p[0]) for p in path[:6]) > 3.0
                ):
                    continue
                if not (
                    g is not None
                    and g < 36
                    or s["rule"]
                    or s["stopPositionM"] is not None
                    or e["observedManeuver"] == "yield"
                    or v < 2.2
                ):
                    continue
                # Include paired corrective stops as well as releases, keep vehicle identities out of the model.
                probs = e["modelResponse"]["maneuver"]["probabilities"]
                key = (k, int(st // 10), act, e["observedManeuver"], v > 2)
                j = dict(
                    type="d1_brake_advance",
                    seed=seed,
                    section=k,
                    frame=t,
                    station=st,
                    side=0,
                    speed=v,
                    action=act,
                    target=a["targetMps"],
                    preview=path,
                    stop=s["stopPositionM"],
                    refChoice=e["observedManeuver"],
                    prior=probs[act],
                    image=e["image"],
                    exposureSHA256=r["inputSHA256"],
                    modelViewSHA256=e["modelViewSHA256"],
                )
                groups[key].append(j)
        rng = np.random.default_rng(46000 + seed)
        a = [v[rng.integers(len(v))] for v in groups.values()]
        rng.shuffle(a)
        # Limit compute while deliberately retaining the rarer original yield decisions.
        a = [j for j in a if j["refChoice"] == "yield"][:145] + [
            j for j in a if j["refChoice"] != "yield"
        ][:190]
        a.sort(key=lambda j: (j["section"], j["frame"]))
        jobs.extend(a)
        print(
            seed,
            len(groups),
            len(a),
            sum(j["refChoice"] == "yield" for j in a),
            flush=True,
        )
    (o / "jobs.json").write_text(json.dumps(jobs, separators=(",", ":")))


if __name__ == "__main__":
    run()
