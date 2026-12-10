"""Measure hypothetical lane occupancy against later recorded traffic, offline only."""

import argparse
import json
import math
from collections import Counter, deque
from pathlib import Path

import numpy as np
from capture_demonstration_bus import integrate


def rotate(x, z, h):
    c, s = math.cos(h), math.sin(h)
    return c * x + s * z, c * z - s * x


def relative(origin, pose):
    dx, dz = rotate(pose[0] - origin[0], pose[1] - origin[1], -origin[2])
    return dx, dz, pose[2] - origin[2]


def separation(x, z, h, other, w, l, a):
    """A positive separating-axis distance lower-bounds body-to-body clearance."""
    delta = (other[0] - x, other[1] - z)
    poles = [
        (math.cos(v), -math.sin(v)) for v in (h, h - math.pi / 2, a, a - math.pi / 2)
    ]

    def dot(u, v):
        return u[0] * v[0] + u[1] * v[1]

    return max(
        abs(dot(delta, k))
        - sum(
            r * abs(dot(j, k))
            for j, r in zip(poles, [1.04, 2.33, w / 2, l / 2], strict=True)
        )
        for k in poles
    )


def measure(ring, stats):
    (r, ref, origin) = ring[0]
    sc = r["roadScene"]
    p = next(
        (
            q
            for q in sc["plans"]
            if q["name"] == "proceed"
            and q["reason"] == "path occupied"
            and q.get("conflict")
        ),
        None,
    )
    if (
        not p
        or r["plannerState"].get("changeFrom") is not None
        or sc["stopPositionM"] is not None
    ):
        return
    offender = next(
        (a for a in sc["actors"] if a["id"] == p["conflict"]["actor"]), None
    )
    if offender is None:
        return
    tr = np.array([[0.0, 0.0, 0.0], *p["timed"]])
    path = np.array(p["path"], float)
    if (
        len(tr) < 5
        or tr[-1, 0] < 3
        or len(path) < 2
        or np.any(np.diff(path[:, 1]) <= 0)
    ):
        return
    clearance = 100.0
    closest = None
    worst = 0.0
    margin = 100.0
    targets = []
    lamps = [v["center"] for v in ref["signals"]]
    for i, (_, q, state) in enumerate(ring):
        t = i / 5
        rx, rz, rh = relative(origin, state)
        x, z = [np.interp(t, tr[:, 0], tr[:, j]) for j in (1, 2)]
        h = math.atan2(
            np.interp(z + 0.25, path[:, 1], path[:, 0])
            - np.interp(z - 0.25, path[:, 1], path[:, 0]),
            0.5,
        )
        ex, ez = rotate(x - rx, z - rz, -rh)
        # Range-limited evaluator drops complete objects when their center leaves the view.
        # Reserve the circumscribed radius of a bus, the whole ego body and a sampling margin.
        boundary = min(24 - abs(ex), ez + 17, 45 - ez) - 11.75
        if boundary < 0.9:
            stats["censored at evaluator boundary"] += 1
            return
        margin = min(margin, boundary)
        if q.get("fallen"):
            stats["fallen occupancy not evaluated"] += 1
            return
        for a in q["actors"]:
            if math.hypot(a["widthM"], a["lengthM"]) / 2 + 3.0 > 11.75:
                raise ValueError("Coverage radius too small")
            ox, oz = rotate(*a["center"], rh)
            sep = separation(
                x,
                z,
                h,
                (ox + rx, oz + rz),
                a["widthM"],
                a["lengthM"],
                rh + math.radians(a["axisDeg"]),
            )
            if sep < clearance:
                clearance = sep
                closest = a["kind"]
                worst = t
        if i and lamps:
            # A static lamp observed at both ends supplies an independent check on the wheel transform.
            new = []
            for a in q["signals"]:
                sx, sz = rotate(*a["center"], rh)
                new.append((sx + rx, sz + rz))
            if new:
                offsets = [min(math.dist(v, w) for w in new) for v in lamps]
                overlap = [d for d in offsets if d < 1.0]
                if overlap and max(overlap) > 0.12:
                    stats["wheel transform mismatch"] += 1
                    return
                if overlap:
                    targets.extend(overlap)
    best = max(
        (
            q["timed"][-1][2]
            for q in sc["plans"]
            if q["allowed"]
            and q["name"] not in ("change_left", "change_right", "back_off")
        ),
        default=0,
    )
    ev = r["decisionInterval"]
    return dict(
        frame=r["observationFrame"],
        camera=r["inputSHA256"],
        case=p["conflict"],
        actor=offender,
        clearanceM=round(clearance, 4),
        sampleTimeS=worst,
        closestKind=closest,
        coverageMarginM=round(margin, 3),
        checkedLandmarks=len(targets),
        maxLandmarkErrorM=round(max(targets, default=0), 5),
        selected=ev["maneuver"],
        modelCalled=ev["modelCalled"],
        extraReachM=round(p["timed"][-1][2] - best, 3),
        nearCrossing=bool(sc["crosswalk"]),
        junction=bool(sc["junction"]),
        originSpeedMps=r["modelInput"]["vehicle"]["wheelSpeedMps"],
    )


def run(archive, out, seed):
    if seed not in (8421, 17389, 29443):
        raise ValueError("Only designated independent cohorts")
    out.mkdir(exist_ok=True, parents=True)
    stats = Counter()
    statuses = Counter()
    with (out / f"{seed}.jsonl").open("w") as sink:
        for sec, g in enumerate(
            json.loads((archive / str(seed) / "sections.json").read_text())["segments"]
        ):
            root = archive / g["directory"]
            pose = (0.0, 0.0, 0.0, 0.0)
            ring = deque(maxlen=16)
            with (
                (root / "drive.jsonl").open() as drives,
                (root / "episodes/evaluator-traffic.jsonl").open() as traffic,
            ):
                last = None
                for a, b in zip(drives, traffic, strict=True):
                    r = json.loads(a)
                    q = json.loads(b)
                    f = q["frame"]
                    if f != r["observationFrame"] or (
                        last is not None and f != last + 12
                    ):
                        raise ValueError("Misaligned physical frame")
                    if (
                        r["operator"]["contacts"]["contacts"]
                        or r["operator"]["collisions"]
                        or r["operator"]["disabled"]
                        or r["operator"]["motion"] != "road"
                    ):
                        break
                    if last is not None:
                        pose = integrate(pose, r["samples"])
                    last = f
                    ring.append((r, q, pose))
                    if len(ring) != 16 or ring[0][1]["frame"] % 36:
                        continue
                    z = measure(ring, stats)
                    if z:
                        z["seed"] = seed
                        z["section"] = sec
                        tag = (
                            "clear samples"
                            if z["clearanceM"] >= 1.0
                            else "touching"
                            if z["clearanceM"] <= 0
                            else "uncertain margin"
                        )
                        statuses[(z["case"]["relation"], tag)] += 1
                        print(json.dumps(z), file=sink)
    rep = dict(exclusions=dict(stats), groups={str(k): v for k, v in statuses.items()})
    (out / f"{seed}-summary.json").write_text(json.dumps(rep, indent=2))
    print(seed, rep, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("archive", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--seed", type=int, required=True)
    run(**vars(a.parse_args()))
