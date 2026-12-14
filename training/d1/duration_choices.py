"""Train and evaluate pairwise D1 choices over uninterrupted observed motion."""

import json
from collections import Counter

import numpy as np
from demonstration_seeds import splits


def build(corpus, out, primary):
    out.mkdir(parents=True, exist_ok=True)
    for k, seeds in splits(True).items():
        seen = set()
        with (out / (k + ".jsonl")).open("w") as w:
            for seed in seeds:
                c = corpus / f"camera-{seed}"
                m = json.loads((c / "summary.json").read_text())
                ref = json.loads((primary / f"camera-{seed}/summary.json").read_text())
                tags = (
                    "seed",
                    "sourceTapeSHA256",
                    "cameraEvidenceSHA256",
                    "seconds",
                    "sampling",
                    "coverage",
                )
                if not (
                    m["measuredDurationPreferences"]
                    and m["teacherOnly"]
                    and m["goalSeedExcluded"]
                    and m["seed"] == seed
                    and all(m[tag] == ref[tag] for tag in tags)
                ):
                    raise ValueError(
                        "The duration schedule must reproduce the complete verified camera exposures"
                    )
                count = 0
                for line in (c / "duration.jsonl").open():
                    row = json.loads(line)
                    i = row["input"]
                    y = row["target"]
                    key = (seed, i["frame"])
                    pairs = {tuple(p) for p in y["pairs"]}
                    if (
                        not pairs
                        or key in seen
                        or i["seed"] != seed
                        or i["frame"] != row["audit"]["sourceFrame"]
                        or set(i["menu"]) != set(y["errors"])
                        or any(
                            a == b or (b, a) in pairs or {a, b} - set(i["menu"])
                            for a, b in pairs
                        )
                        or not 0.6 <= y["seconds"] <= 3
                    ):
                        raise ValueError(
                            "Contradictory or duplicate measured-duration preferences"
                        )
                    count += 1
                    seen.add(key)
                    w.write(line)
                if count != m["stats"].get("duration preferences", 0):
                    raise ValueError("Truncated duration targets")


def pairs(rows):
    out = []
    by = Counter()
    bins = Counter((r["loc"][0], r["loc"][1], r["loc"][2] // 240) for r in rows)
    for r in rows:
        loc = r["loc"]
        menu = r["actions"]
        labels = r["y"]["pairs"]
        p = r["p"][r["idx"]]
        for a, b in labels:
            i, j = menu.index(a), menu.index(b)
            d = float(np.log(max(1e-8, p[i]) / max(1e-8, p[j])))
            w = 1 / (len(labels) * np.sqrt(bins[(*loc[:2], loc[2] // 240)]))
            w *= r.get("trainingWeight", 1.0)
            by[loc[0]] += w
            out.append(
                (
                    r["x"][i] - r["x"][j],
                    d,
                    0.97,
                    w,
                    loc[0],
                )
            )
    return [(x, p, y, w / (len(by) * by[k])) for x, p, y, w, k in out]


def grade(rows, weight, strength, predict):
    z = dict(
        corrected=0,
        regressed=0,
        unranked=0,
        measuredSeconds=0.0,
        trajectoryErrorReductionM=0.0,
    )
    for r in rows:
        n = r["names"]
        a = n[int(np.argmax(r["p"]))]
        b = n[int(np.argmax(predict(r, weight, strength)))]
        if a == b:
            continue
        y = r["y"]
        labels = y["pairs"]
        if [b, a] in labels:
            z["corrected"] += 1
        elif [a, b] in labels:
            z["regressed"] += 1
        else:
            z["unranked"] += 1
            continue
        z["measuredSeconds"] += y["seconds"]
        z["trajectoryErrorReductionM"] += y["errors"][a][1] - y["errors"][b][1]
    return z
