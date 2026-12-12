"""Learn progress on a single short interval from independently driven wheel traces."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS, SECTIONS, TEACHERS, paired_tape
from fit_queue_tracking import export

from drivers.local_vision import reserve_response
from drivers.local_vision import short_approach as model
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.trajectory_planner import pedal_acceleration


def collect(root, seed, native):
    src, frames = paired_tape(root, seed, native)
    if not native:
        with gzip.open(src.parent / "teacher-motion.jsonl.gz") as f:
            arcs = {row["frame"]: row for row in map(json.loads, f)}
    with src.open() if native else gzip.open(src) as f:
        for row in map(json.loads, f):
            s = row["roadScene" if native else "scene"]
            p = s["plans"][1]
            c = p["conflict"]
            if not c or p["name"] != "proceed" or p["targetLaneSide"] or p["indicator"] != "off":
                continue
            q = row["observation"]
            fr = row["observationFrame" if native else "frame"]
            if (
                s["stopPositionM"] is not None
                or s["occludedSides"]
                or q["surround"]["cornerHazard"]
                or "turnApexAheadM" in p
                or "laneEndAheadM" in s
                or fr + 36 not in frames
                or any(
                    a["kind"] in ("pedestrian", "bicycle", "motorcycle")
                    and abs(a["at"][0]) < 6
                    and -2 < a["at"][1] < 35
                    for a in s["actors"]
                )
            ):
                continue
            a = next(a for a in s["actors"] if a["id"] == c["actor"])
            # Historical archives report the quarter-second conflict sample
            # rounded to tenths. Recover its unique index in the checked path.
            t = round(c["timeS"] * 4) / 4
            evidence = model.evidence(
                q["vehicle"],
                q["vision"],
                {**a, "footprint": a.get("observedFootprint", a["footprint"])},
                t,
                p["targetMps"],
            )
            if evidence is None:
                continue
            _, v, limit = evidence
            if native:
                yield fr, evidence, None
            else:
                if row["pixels"] != arcs[fr]["pixels"] or row["seed"] != seed:
                    raise ValueError("Wrong instructor camera exposure")
                arc = arcs[fr]["arc"]
                if len(arc) < 3:
                    continue
                demand = min((arc[0][2] - v) / 0.2, (arc[2][2] - v) / 0.6)
                yield fr, evidence, max(0.0, min(3.55, demand, 2.4 * (limit - v)))


def nominal(e, setting):
    x, v, limit = e
    goal = min(v + 1.8, limit)
    gain = reserve_response.response_gain(setting, x[2] * 3)
    return goal, gain, pedal_acceleration(v, goal, reserve_gain=gain)


def fit(rows, setting, temper):
    x = np.array([e[0] for _, e, _ in rows])
    y = np.array([target for _, _, target in rows])
    # Penalize excessive acceleration four times as heavily as waiting.
    weight = np.ones(len(y))
    for _ in range(12):
        xt = (x * weight[:, None]).T
        beta = np.linalg.solve(xt @ x + 4 * np.eye(model.SIZE), xt @ y)
        weight = np.where(x @ beta > y, 4.0, 1.0)
    if temper:
        # Regress the acceleration error of the parent approach target.
        baseline = [nominal(e, setting)[2] for _, e, _ in rows]
        z = np.array([model.design(e, a) for (_, e, _), a in zip(rows, baseline, strict=True)])
        residual = np.linalg.solve(z.T @ z + 5 * np.eye(z.shape[1]), z.T @ (y - baseline))
        beta = np.r_[beta, residual]
    return tuple(beta.tolist())


def grade(rows, beta, setting):
    offers = []
    reduction = 0.0
    tempered = []
    old = []
    new = []
    for fr, e, target in rows:
        if len(beta) > model.SIZE and e[0][4] + 2 >= 1.5:
            goal, gain, base = nominal(e, setting)
            adj = model.settle(e, beta, e[1], goal, gain)
            if adj is not None:
                changed = pedal_acceleration(e[1], goal, reserve_gain=adj)
                assert 0 < changed < base
                tempered.append(fr)
                if target is not None:
                    reduction += (base - target) ** 2 - (changed - target) ** 2
        offer = model.proposal(e, beta)
        if offer is not None:
            assert e[1] < offer <= e[2] + 1e-7
            offers.append(fr)
        if target is not None:
            # The fallback is a zero-increment target. Compare its error
            # with the learned request before the trajectory veto.
            old.append(target**2)
            gain = None
            if (
                setting
                and offer
                and reserve_response.eligible(
                    0.25, e[1], offer, None, continuous=reserve_response.continuous_support(setting)
                )
            ):
                gain = reserve_response.response_gain(setting, 3 * e[0][2])
            new.append((pedal_acceleration(e[1], offer or e[1], reserve_gain=gain) - target) ** 2)
    return {
        "n": len(rows),
        "tempered": len(tempered),
        "halfSecondReduction": reduction,
        "offers": len(offers),
        "first": offers[:4],
        "squaredErrorReduction": sum(old) - sum(new),
    }


def train(root, parent, out, temper=False):
    out.mkdir(exist_ok=True, parents=True)
    setting = reserve_response.load(parent / reserve_response.FILE, parent / WEIGHTS)
    teachers = {s: list(collect(root, s, False)) for s in TEACHERS}

    (out / "instructor.json").write_text(json.dumps(teachers))

    def learn(skip=None):
        return fit([r for s in TEACHERS[:4] if s != skip for r in teachers[s]], setting, temper)

    cv = {s: grade(teachers[s], learn(s), setting) for s in TEACHERS[:4]}
    beta = learn()
    held = {s: grade(teachers[s], beta, setting) for s in TEACHERS[4:]}
    native = {
        s: grade(list(collect(root, s, True)), beta, setting) for s in (11003, *SECTIONS, *DEPTH_SECTIONS)
    }
    passed = (
        all(
            x["squaredErrorReduction"] > 0 and (not temper or x["halfSecondReduction"] > 0)
            for x in (*cv.values(), *held.values())
        )
        and native[11003]["offers"] >= 20
    )
    if passed:
        export(parent, out, beta, module=model, key="beta")
    report = {"passed": passed, "beta": beta, "cv": cv, "held": held, "native": native}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(passed, cv, held, native[11003], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--temper", action="store_true")
    train(**vars(parser.parse_args()))
