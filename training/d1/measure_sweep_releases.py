"""Replay the recorded occupied three-second tube to measure which lead forecasts can reopen it."""

import argparse, json, math
from collections import Counter
from pathlib import Path
import numpy as np
from drivers.local_vision.trajectory_planner import forecast_intersection


def threshold(plan, actor):
    # Rounded timed points omit the stopping-distance extension. A surviving
    # overlap rejects the extension too. A cleared prefix is only a candidate.
    path = []
    xp = zp = 0.0
    for t, x, z in plan["timed"]:
        angle = math.atan2(x - xp, z - zp) if (x, z) != (xp, zp) else 0.0
        path.append((t, x, z, angle))
        xp, zp = x, z
    if not path or max(abs(angle) for _, _, _, angle in path) > math.radians(15):
        return None
    sh = actor["footprint"]
    cx, cz = sh["center"]

    def hit(slope):
        for q in path:
            z = cz + max(0, q[0] - 0.8) * slope
            m = {**actor, "footprint": {**sh, "center": [cx, z]}}
            if forecast_intersection([q], [m]):
                return q[0]
        return None

    t0 = hit(0)
    if t0 is None or abs(t0 - plan["conflict"]["timeS"]) > 0.3:
        return None
    if hit(12) is not None:
        return 99.0
    lo, hi = 0.0, 12.0
    for _ in range(10):
        mid = (lo + hi) / 2
        if hit(mid) is None:
            hi = mid
        else:
            lo = mid
    return hi


def run(recorded, labels, out):
    out.mkdir(exist_ok=True, parents=True)
    for seed in (8421, 17389, 29443):
        with np.load(labels / f"{seed}.npz") as src:
            loc = src["loc"]
        keys = {tuple(v[:3]): i for i, v in enumerate(loc) if v[3]}
        need = np.full(len(loc), np.inf)
        audit = Counter()
        for ix, s in enumerate(
            json.loads((recorded / str(seed) / "sections.json").read_text())["segments"]
        ):
            frameids = {f for i, f, tid in keys if i == ix}
            if not frameids:
                continue
            for l in (recorded / s["directory"] / "drive.jsonl").open():
                r = json.loads(l)
                f = r["observationFrame"]
                if f not in frameids:
                    continue
                sc = r["roadScene"]
                actors = {a["id"]: a for a in sc["actors"]}
                for p in sc["plans"]:
                    if (
                        p["allowed"]
                        or not p.get("conflict")
                        or p["name"] not in ("proceed", "follow")
                    ):
                        continue
                    tid = p["conflict"]["actor"]
                    idx = keys.get((ix, f, tid))
                    if idx is None:
                        continue
                    z = threshold(p, actors[tid])
                    audit["plans"] += 1
                    if z is not None:
                        need[idx] = min(need[idx], z)
                        audit["originalRecreated"] += 1
        np.save(out / f"{seed}.npy", need)
        print(seed, audit, "possible below 7 m/s", int((need <= 7).sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("recorded", "labels", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
