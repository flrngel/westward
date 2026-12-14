"""Compare subsequent progress to distinguish tutor demonstrations from successful student actions."""

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from commitment_preferences import target as duration_target
from control_preferences import target as control_target

from drivers.local_vision.recovery_control import maneuver_command


SEEDS = {"train": 8421, "validation": 17389, "test": 29443}


def clean(q):
    u = q["onward"]
    return bool(
        not q["preUnsafe"]
        and u
        and not any(
            u.get(k)
            for k in ("off", "red", "disabled", "collisions", "contacts", "invalid")
        )
        and (u.get("frames") == 2520 or q["atGoal"])
    )


def gain(a, b):
    """Time saved by b at common downstream road locations across both 45 s sequences."""
    if (
        a["firstMark"] != b["firstMark"]
        or abs(a["originStationM"] - b["originStationM"]) > 1e-6
    ):
        raise ValueError("Different starting position")
    aa, bb = a["milestones"], b["milestones"]
    if any(
        sorted(seq) != seq or any(not 0 <= t <= 45 for t in seq) for seq in (aa, bb)
    ):
        raise ValueError("Invalid timing receipt")
    n = max(len(aa), len(bb))
    dt = (
        0
        if n < 2
        else statistics.median(
            (aa[i] if i < len(aa) else 45) - (bb[i] if i < len(bb) else 45)
            for i in range(n // 2, n)
        )
    )
    return dt, b["endStationM"] - a["endStationM"]


def run(corpus, out):
    out.mkdir(exist_ok=True, parents=True)
    jobs = json.loads((corpus / "jobs.json").read_text())
    seen = set()
    audit = {}
    for phase, seed in SEEDS.items():
        stats = Counter()
        missing = []
        srcs = [r for r in jobs if r["seed"] == seed]
        log = (corpus / f"physical-{seed}.log").read_text()
        excluded = {
            int(ix): int(fr)
            for ix, fr in re.findall(
                rf"EXCLUDED remaining section {seed} (\d+) \d+ Error: Actor geometry mismatch at (\d+)",
                log,
            )
        }
        with (out / f"{phase}.jsonl").open("w") as target:
            for j in srcs:
                ix, fr = j["section"], j["frame"]
                key = (seed, ix, fr)
                stats["registered"] += 1
                if key in seen:
                    raise ValueError("Duplicate student source")
                seen.add(key)
                f = corpus / "physical" / f"{seed}-{ix}-{fr}.json"
                if not f.exists():
                    if ix not in excluded or fr < excluded[ix]:
                        raise ValueError(f"Unaccounted physical source {key}")
                    stats["excluded after archive divergence"] += 1
                    missing.append([ix, fr, excluded[ix]])
                    continue
                q = json.loads(f.read_text())
                r = json.loads(
                    (corpus / "media" / f"{seed}-{ix}" / f"{fr}.json").read_text()
                )
                i = r["input"]
                s = i["state"]
                r["modelInput"] = s
                if (
                    q["job"] != j
                    or i["pixels"] != j["pixels"]
                    or i["pixels"] != q["modelViewSHA256"]
                    or q["exposureSHA256"] != j["exposureSHA256"]
                    or (i["seed"], i["section"], i["frame"]) != key
                ):
                    raise ValueError("Unmatched student observation")
                a, b = q["arms"]["student"], q["arms"]["teacher"]
                stats["restored"] += 1
                if not (clean(a) and clean(b)):
                    stats["unverified or unsafe"] += 1
                    continue
                stats["both clean"] += 1
                dt, dm = gain(a, b)
                if dt >= 0.6 and dm >= 3:
                    chosen = "teacher"
                elif dt <= -0.6 and dm <= -3:
                    chosen = "student"
                else:
                    chosen = None
                if chosen:
                    stats["durable " + chosen] += 1
                u = r["observation"]
                scene = r["roadScene"]
                n = r["decisionInterval"]["maneuver"]
                plan = next(
                    p for p in scene["plans"] if p["allowed"] and p["name"] == n
                )
                command = maneuver_command(
                    n,
                    plan,
                    u["vehicle"],
                    u["vision"],
                    u["routeEstimate"],
                    scene,
                    u["surround"]["cornerHazard"],
                )
                if command != j["tape"][0]:
                    stats["different current servo"] += 1
                    continue
                y = {}
                for name, arm in (("student", a), ("teacher", b)):
                    y[name] = dict(
                        controls=control_target(r, arm["first"], arm["arc"], command),
                        duration=duration_target(r, arm["first"], arm["arc"], command),
                        future=[arm["arc"][k] for k in (4, 14)],
                    )
                for n in ("controls", "duration"):
                    if chosen and y[chosen][n]:
                        stats["signed " + n] += 1
                item = dict(
                    input=i,
                    trajectories=y,
                    selectedSequence=chosen,
                    secondsSavedByTutor=dt,
                    metersGainedByTutor=dm,
                    audit=dict(
                        sourceFrame=fr,
                        camera=j["exposureSHA256"],
                        physicalSHA256=hashlib.sha256(f.read_bytes()).hexdigest(),
                    ),
                )
                target.write(json.dumps(item) + "\n")
        audit[phase] = dict(seed=seed, counts=stats, excluded=missing)
    if len(seen) != len(jobs):
        raise ValueError("Unexpected traffic seed in selected student sources")
    (out / "report.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
