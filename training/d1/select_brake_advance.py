"""Gather paired native decision contexts without selecting labels or physical outcomes."""

from pathlib import Path
from collections import defaultdict
import os, math, json, numpy as np
from decision_dataset import rows
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("corpus", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--challenging", action="store_true")
args = parser.parse_args()
d, o, hard = args.corpus, args.output, args.challenging
o.mkdir(exist_ok=True, parents=True)


def run():
    jobs = []
    for seed in (8421, 17389, 29443):
        groups = defaultdict(list)
        for k, seg in enumerate(
            json.load(open(d / str(seed) / "sections.json"))["segments"]
        ):
            p = d / seg["directory"]
            refs = (
                {q["frame"]: q for q in rows(p / "episodes/evaluator-traffic.jsonl")}
                if hard
                else {}
            )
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
                    or v > (8.5 if hard else 6.5)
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
                    or a["targetMps"] < (0.25 if hard else 0.72)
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
                risk = None
                if hard:
                    future = [refs[tt] for tt in range(t, t + 121, 12) if tt in refs]
                    if len(future) < 9:
                        continue
                    # Enrich the training corpus with difficult REAL encounters. This screening
                    # is deliberately offline and never enters the D1 inputs or its action menu.
                    immediate = False
                    person = False
                    red = False
                    dist = 999.0
                    for rr in future:
                        for actor in rr["actors"]:
                            ax, az = actor["center"]
                            ang = math.radians(actor["axisDeg"])
                            w = 0.5 * (
                                abs(math.cos(ang)) * actor["widthM"]
                                + abs(math.sin(ang)) * actor["lengthM"]
                            )
                            l = 0.5 * (
                                abs(math.cos(ang)) * actor["lengthM"]
                                + abs(math.sin(ang)) * actor["widthM"]
                            )
                            if (
                                -0.8 < az + l
                                and az - l - 2.33 < max(7, 1.6 * v + 0.50 * v * v / 3.8)
                                and abs(ax) < 1.35 + w
                            ):
                                immediate = True
                                dist = min(dist, az - l - 2.33)
                                person |= actor["kind"] in ("pedestrian", "bike")
                        red |= any(
                            q["onRoute"]
                            and q["aspect"] == "red"
                            and -0.3 < q["stopLine"][1] < max(7, 2.6 * v)
                            and abs(q["stopLine"][0]) < 7
                            for q in rr["signals"]
                        )
                    if not (immediate or red):
                        continue
                    risk = (
                        "person"
                        if person
                        else "red"
                        if red
                        else "close"
                        if dist < 3.0
                        else "traffic"
                    )
                else:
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
                key = (
                    (k, int(st // 5), act, risk, v > 2)
                    if hard
                    else (k, int(st // 10), act, e["observedManeuver"], v > 2)
                )
                j = dict(
                    type="d1_brake_advance",
                    holdTicks=11 if hard else 6,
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
                if hard:
                    j["risk"] = risk
                groups[key].append(j)
        rng = np.random.default_rng(46000 + seed)
        a = [v[rng.integers(len(v))] for v in groups.values()]
        rng.shuffle(a)
        # Limit compute while deliberately retaining the rarer original yield decisions.
        a = (
            sorted(
                a,
                key=lambda j: (
                    j["risk"] not in ("person", "red", "close"),
                    j["risk"] == "traffic",
                ),
            )[:430]
            if hard
            else [j for j in a if j["refChoice"] == "yield"][:145]
            + [j for j in a if j["refChoice"] != "yield"][:190]
        )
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
