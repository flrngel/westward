"""Supervise individual D1 wait/release pairs using matched physical continuations."""

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from demonstration_seeds import splits


def status(z):
    after = z.get("after", {})
    if z.get("bad") or any(
        after.get(k) for k in ("contacts", "collisions", "red", "off", "disabled")
    ):
        return "incident"
    if (
        after.get("invalid")
        or "firstMark" not in z
        or (z.get("frames") != 5400 and not z.get("arrived"))
    ):
        return "unmeasured"
    return "clean"


def compare(y, z):
    sy, sz = status(y), status(z)
    if sy != "clean" or sz != "clean":
        return {"status": [sy, sz]}
    if y["firstMark"] != z["firstMark"]:
        raise ValueError("Different initial route station in matched controls")
    a, b = y["milestones"], z["milestones"]
    # At least two milestones need to have been reached by both arms.
    n = min(len(a), len(b))
    if n < 2 or not all("60" in t["at"] for t in (y, z)):
        return {"status": [sy, sz]}
    return {
        "status": [sy, sz],
        "savedS": statistics.median(
            i - j for i, j in zip(a[n // 2 : n], b[n // 2 : n], strict=True)
        ),
        "progress60M": z["at"]["60"] - y["at"]["60"],
        "progress90M": z["progressM"] - y["progressM"],
    }


def label(metrics):
    if all(m["status"][0] == "clean" for m in metrics) and any(
        m["status"][1] == "incident" for m in metrics
    ):
        return "unsafe release"
    for sign, reason in ((1, "earlier release"), (-1, "better hold")):
        if all(
            "savedS" in m
            and sign * m["savedS"] >= 0.6 - 1e-6
            and min(sign * m[k] for k in ("progress60M", "progress90M")) >= 3.0
            for m in metrics
        ):
            return reason
    return None


def build(root, out):
    jobs = json.loads((root / "jobs.json").read_text())
    teacher = bool(jobs) and all(j["type"] == "teacher_wait" for j in jobs)
    registry = {s: k for k, ss in splits(teacher).items() for s in ss}
    if teacher:
        for seed in sorted({j["seed"] for j in jobs}):
            checked = json.loads((root / f"verified-{seed}.json").read_text())
            if (
                len(checked["source"]) != 64
                or len(checked["cameraSchedule"]) != 64
                or checked["jobs"] != sum(j["seed"] == seed for j in jobs)
            ):
                raise ValueError("Incomplete teacher camera replay")
    keys = set()
    counts = {k: Counter() for k in splits()}
    rows = {k: [] for k in splits()}
    exclusions = []
    unmatched = []
    for j in jobs:
        seed, sec, f = (j[k] for k in ("seed", "section", "frame"))
        key = (seed, sec, f)
        if (
            key in keys
            or (seed not in registry if teacher else seed not in (8421, 17389, 29443))
            or j["type"] != ("teacher_wait" if teacher else "native_wait")
        ):
            raise ValueError("Wrong seed, exposure type or duplicate native wait")
        keys.add(key)
        split = registry[seed]
        q = root / "physical" / f"{seed}-{sec}-{f}.json"
        if not q.exists():
            if (
                not teacher
                and seed == 8421
                and sec == 0
                and f >= 23760
                and "Actor geometry mismatch at 23760"
                in (root / "physical-8421.log").read_text()
            ):
                exclusions.append(key)
                continue
            unmatched.append(key)
            continue
        z = json.loads(q.read_text())
        i = json.loads((root / "media" / f"{seed}-{sec}" / f"{f}.json").read_text())
        with Image.open(root / "media" / i["image"]) as image:
            if (
                image.size != (864, 360)
                or hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
                != j["pixels"]
            ):
                raise ValueError("Changed D1 image")
        names = list(j["actions"])
        if (
            z["job"] != j
            or z["exposureSHA256"] != j["exposureSHA256"]
            or i["pixels"] != z["modelViewSHA256"]
            or i["pixels"] != j["pixels"]
            or (seed, sec, f) != tuple(i[k] for k in ("seed", "section", "frame"))
            or i["menu"] != list(i["state"]["feasiblePaths"])
            or not set(names) <= set(i["menu"])
            or "yield" not in names
            or any(set(z["runs"][n]) != set(names) for n in ("2", "8"))
        ):
            raise ValueError("Changed exposure, actions or branch")
        counts[split]["measured exposures"] += 1
        target = []
        for name in names:
            if name == "yield":
                continue
            metrics = [
                compare(z["runs"][n]["yield"], z["runs"][n][name]) for n in ("2", "8")
            ]
            reason = label(metrics)
            counts[split][reason or "inconclusive"] += 1
            if reason:
                target.append(
                    {
                        "release": name,
                        "prefer": name if reason == "earlier release" else "yield",
                        "reason": reason,
                        "outcomes": metrics,
                    }
                )
        if target:
            rows[split].append(
                {
                    "input": i,
                    "target": {"measuredPairs": target},
                    "audit": {
                        "exposure": j["exposureSHA256"],
                        "recordedChoice": j["chosen"],
                    },
                }
            )
    report = {
        "complete": not unmatched,
        "counts": counts,
        "actorMismatch": exclusions,
        "unmatched": unmatched,
        "signedExposures": {k: len(a) for k, a in rows.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    if unmatched:
        raise ValueError(f"Missing {len(unmatched)} physical wait exposures")
    for k, rr in rows.items():
        (out / f"{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rr))
    return report


def comparisons(rows):
    samples = []
    totals = Counter()
    for r in rows:
        actions, p, x = r["actions"], r["p"][r["idx"]], r["x"]
        for y in r["y"]["measuredPairs"]:
            b = y["release"] if y["prefer"] == "yield" else "yield"
            i, j = actions.index(y["prefer"]), actions.index(b)
            w = (
                r.get("trainingWeight", 1.0)
                * (2 if y["reason"] == "unsafe release" else 1)
                / len(r["y"]["measuredPairs"])
            )
            seed = r["loc"][0]
            totals[seed] += w
            samples.append(
                (
                    x[i] - x[j],
                    float(np.log(max(1e-8, p[i]) / max(1e-8, p[j]))),
                    0.985,
                    w,
                    seed,
                )
            )
    return [(x, p, y, w / (len(totals) * totals[s])) for x, p, y, w, s in samples]


def hazards(rows):
    return [
        r["x"][r["actions"].index("yield")] - r["x"][r["actions"].index(y["release"])]
        for r in rows
        for y in r["y"]["measuredPairs"]
        if y["reason"] == "unsafe release"
    ]


def grade(rows, w, strength, predict):
    counts = Counter(
        {
            k: 0
            for k in (
                "measuredPairs",
                "referenceWaits",
                "corrected",
                "regressed",
                "newDanger",
                "ungradedChanges",
                "savedS",
            )
        }
    )
    for r in rows:
        a = r["names"][int(np.argmax(r["p"]))]
        b = r["names"][int(np.argmax(predict(r, w, strength)))]
        counts["referenceWaits"] += int(a == "yield")
        ys = r["y"]["measuredPairs"]
        counts["measuredPairs"] += len(ys)
        if a == b:
            continue
        # Never assign a counterfactual advantage between two untested alternatives.
        scored = False
        for y in ys:
            if y["reason"] == "unsafe release" and b == y["release"]:
                counts["newDanger"] += 1
            if {a, b} != {"yield", y["release"]}:
                continue
            scored = True
            sign = 1 if b == y["prefer"] else -1
            counts["corrected" if sign == 1 else "regressed"] += 1
            if y["reason"] != "unsafe release":
                counts["savedS"] += sign * min(abs(m["savedS"]) for m in y["outcomes"])
        counts["ungradedChanges"] += int(not scored)
    return dict(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(json.dumps(build(args.root, args.out)))
