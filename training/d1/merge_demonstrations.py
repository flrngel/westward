"""Combine camera sampling schedules for the same verified, complete drives."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from demonstrated_choices import build
from demonstration_seeds import splits


def combine(roots, output, *, extended=False):
    assignments = splits(extended)
    # Earlier roots take precedence, so a corrected lane measurement wins at
    # an overlapping frame. A second trajectory with the same seed is a
    # different drive and must be processed as a separate experiment.
    if not roots or len({p.resolve() for p in roots}) != len(roots):
        raise ValueError("Expected distinct sampling schedules")
    media = output / "media"
    media.mkdir(parents=True, exist_ok=True)
    combined = {name: {} for name in assignments}
    hashes = {}
    stats = Counter()
    for i, root in enumerate(roots):
        member = output / f"schedule-{i}"
        build(root, member, motion_targets=True, extended=extended)
        alias = media / f"s{i}"
        if alias.is_symlink() and alias.resolve() != root.resolve():
            raise ValueError("This media alias points to a different capture")
        if not alias.exists():
            alias.symlink_to(root.resolve(), target_is_directory=True)
        for split, seeds in assignments.items():
            for seed in seeds:
                source = json.loads((root / f"{seed}-browser-receipt.json").read_text())
                capture = json.loads((root / f"camera-{seed}/summary.json").read_text())
                digest = capture["sourceTapeSHA256"]
                if (
                    not source["reachedGoal"]
                    or source["incident"]
                    or not capture["cameraEvidenceSHA256"]
                    or source["sourceTapeSHA256"] != digest
                    or hashes.setdefault(seed, digest) != digest
                ):
                    raise ValueError(
                        "Every schedule must observe the same complete safe drive"
                    )
            for line in (member / f"{split}.jsonl").open():
                row = json.loads(line)
                r = row["input"]
                loc = r["seed"], r["frame"]
                if r["seed"] not in seeds or loc[0] == 61583:
                    raise ValueError("Unregistered traffic seed")
                if loc in combined[split]:
                    stats["overlaps"] += 1
                    stats["differentTargetAtOverlap"] += int(
                        combined[split][loc]["target"]["label"]
                        != row["target"]["label"]
                    )
                    continue
                path = Path(r["image"])
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or not (root / path).is_file()
                ):
                    raise ValueError("Image outside verified corpus or missing")
                r["image"] = str(Path(alias.name) / path)
                combined[split][loc] = row
                stats[f"schedule-{i}:{split}"] += 1
    dataset = output / "dataset"
    dataset.mkdir(exist_ok=True)
    digests = {}
    for split, rows in combined.items():
        if not rows:
            raise ValueError("No observed decisions for " + split)
        b = "".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)).encode()
        (dataset / f"{split}.jsonl").write_bytes(b)
        digests[split] = hashlib.sha256(b).hexdigest()
    receipt = {
        "sourceTapeSHA256": hashes,
        "seeds": assignments,
        "counts": dict(stats),
        "datasetSHA256": digests,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument(
        "--extended",
        action="store_true",
        help="Include both additional registered training seeds in every schedule",
    )
    a = p.parse_args()
    print(json.dumps(combine(a.roots, a.output, extended=a.extended)))
