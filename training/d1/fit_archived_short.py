"""Join verified physical continuations to the exact frozen D1 inputs used in an archive."""

import argparse
from collections import Counter
import json
from pathlib import Path

from fit_mixed_horizons import source
from fit_short_preference import anchor_sets, run
from fresh_preferences import target_for


def bind(corpus, folders, trials):
    indexed = {}
    for f in folders:
        labels = {
            (r["seed"], r["section"], r["frame"]): r
            for r in json.loads((f / "paired-labels.json").read_text())
        }
        for seed, group in source(corpus, f).items():
            for (section, frame), (sig, item) in group.items():
                key = seed, section, frame
                px = labels[key]["modelViewSHA256"]
                if key in indexed and (sig, px) != indexed[key][:2]:
                    raise ValueError("Input differs between the two physical horizons")
                indexed[key] = sig, px, item
    sets = {k: [] for k in ("train", "validation", "test")}
    jobs = {
        (j["seed"], j["section"], j["frame"]): j
        for j in json.loads((trials / "jobs.json").read_text())
    }
    if jobs.keys() != indexed.keys():
        raise ValueError("Unmatched training source")
    for key, j in jobs.items():
        seed, section, frame = key
        p = trials / "physical" / f"{seed}-{section}-{frame}.json"
        r = json.loads(p.read_text())
        _, px, (n, h, s, prior, *_) = indexed[key]
        if not (
            r["job"]["action"] == n[1] == j["action"]
            and r["frame"] == frame
            and r["exposureSHA256"] == j["exposureSHA256"]
            and r["modelViewSHA256"] == px
        ):
            raise ValueError("Physical fork does not match the original D1 decision")
        y = target_for(n[1], (r["keep"], r["shift"]), r["follow"])
        if y:
            sets[{8421: "train", 17389: "validation", 29443: "test"}[seed]].append(
                (n, h, s, prior, y, key)
            )
    return sets


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for key in (
        "corpus",
        "paired",
        "longer",
        "trials",
        "reference",
        "anchors",
        "westward",
        "out",
    ):
        a.add_argument(key, type=Path)
    p = a.parse_args()
    sets = bind(p.corpus, [p.paired, p.longer], p.trials)
    print(
        {k: dict(Counter(row[4]["reason"] for row in v)) for k, v in sets.items()},
        flush=True,
    )
    result = run(sets, anchor_sets(p.anchors, p.westward), p.reference, p.out)
    print({k: v for k, v in result.items() if k != "candidates"})
