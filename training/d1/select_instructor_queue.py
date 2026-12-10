"""Pick the slowest sustained mixed moving/standing interval from an unscored training trip."""

import argparse
import json
from pathlib import Path
from demonstration_seeds import splits
from teacher_queue_returns import sha


def choose(src, seed, out):
    if seed not in splits(True)["train"]:
        raise ValueError("Training traffic only")
    tape = src / f"{seed}-source.jsonl"
    ref = json.loads((src / f"{seed}-browser-receipt.json").read_text())
    if (
        ref["sourceTapeSHA256"] != sha(tape)
        or ref["incident"]
        or not ref["reachedGoal"]
    ):
        raise ValueError("Verified completed incumbent required")
    with tape.open() as srcf:
        rows = [
            (q["frame"] / 60, q["odo"], q["bus"][-1]["wheelSpeedMps"])
            for l in srcf
            if (q := json.loads(l))
        ]
    options = []
    for i in range(100, len(rows) - 750, 75):
        b = rows[i : i + 750]
        a = b[0]
        still = sum(v < 0.5 for _, _, v in b) / len(b)
        if not (700 < a[1] < 12400 and 0.15 <= still <= 0.70 and a[0] + 150 < 1800):
            continue
        options.append((b[-1][1] - a[1], a[0], a[1], still))
    dist, begin, od, still = min(options)
    rec = dict(
        seed=seed,
        distanceIn150sM=dist,
        initialOdometerM=od,
        stoppedFraction=still,
        prefix=int(begin) - 12,
        check=int(begin) + 150,
        source=ref["sourceTapeSHA256"],
    )
    out.write_text(json.dumps(rec, indent=2))
    print(rec)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    choose(**vars(p.parse_args()))
