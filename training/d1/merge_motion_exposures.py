"""Reuse verified camera, control and trajectory receipts for duration supervision."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from PIL import Image

from commitment_preferences import target
from demonstration_seeds import splits


def label(row, *, measured_bends=False):
    if row["schema"] != "westward.checked-motion.v2":
        raise ValueError("Missing the complete checked paths and delivered controls")
    opts = row["options"]
    s = row["state"]
    cmds = {p["name"]: p["control"] for p in opts}
    if set(cmds) != set(s["feasiblePaths"]) or len(cmds) != len(opts):
        raise ValueError("Different candidate paths")
    source = row["source"]
    scene = {"plans": opts}
    r = {
        "observation": {"vehicle": s["vehicle"]},
        "roadScene": scene,
        "modelInput": s,
        "decisionInterval": {"maneuver": row["selected"]},
    }
    for bend, clipped in [(False, False), (False, True)] + (
        [(True, False), (True, True)] if measured_bends else []
    ):
        y = target(
            r,
            source["command"],
            source["arc"],
            cmds[row["selected"]],
            commands=cmds,
            preview_limited=clipped,
            measured_bend=bend,
        )
        if y:
            return y


def link(src, dst):
    if dst.exists() and not os.path.samefile(src, dst):
        if (
            hashlib.sha256(src.read_bytes()).digest()
            != hashlib.sha256(dst.read_bytes()).digest()
        ):
            raise ValueError(f"Different pixels at {dst.name}")
    elif not dst.exists():
        dst.symlink_to(src.resolve())


def run(envelopes, reference, out, measured_bends=False):
    stats = {}
    for part, seeds in splits(True).items():
        counts = Counter()
        for seed in seeds:
            c = envelopes / f"camera-{seed}"
            old = reference / f"camera-{seed}"
            new = out / f"camera-{seed}"
            new.mkdir(parents=True, exist_ok=True)
            src = json.loads((c / "summary.json").read_text())
            baseline = json.loads((old / "summary.json").read_text())
            if not (
                src["seed"] == baseline["seed"] == seed
                and src["goalSeedExcluded"]
                and src["teacherOnly"]
                and src["measuredMotionEnvelope"]
                and baseline["measuredDurationPreferences"]
                and all(
                    src[k] == baseline[k]
                    for k in (
                        "sourceTapeSHA256",
                        "cameraEvidenceSHA256",
                        "coverage",
                        "seconds",
                        "sampling",
                    )
                )
            ):
                raise ValueError("Mismatched whole-drive source or camera schedule")
            rows = {}
            saved = 0
            for line in (old / "duration.jsonl").open():
                item = json.loads(line)
                fr = item["input"]["frame"]
                if fr in rows:
                    raise ValueError("Repeated reference exposure")
                im = Path(item["input"]["image"])
                link(reference / im, out / im)
                rows[fr] = item
                counts["original"] += 1
            for line in (c / "envelope.jsonl").open():
                row = json.loads(line)
                saved += 1
                if "decision" not in row:
                    continue
                fr = row["frame"]
                y = label(row, measured_bends=measured_bends)
                if not y:
                    continue
                pic = row["decision"]
                im = Path(pic["image"])
                if fr in rows:
                    if (
                        rows[fr]["input"]["pixels"] != pic["pixels"]
                        or rows[fr]["target"]["pairs"] != y["pairs"]
                    ):
                        raise ValueError(
                            "Existing exposure has different pixels or supervision"
                        )
                    continue
                with Image.open(envelopes / im) as image:
                    if (
                        hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
                        != pic["pixels"]
                    ):
                        raise ValueError("Unverified native exposure")
                link(envelopes / im, out / im)
                s = row["state"]
                rows[fr] = dict(
                    input={
                        **pic,
                        "seed": seed,
                        "frame": fr,
                        "section": fr // 5400,
                        "state": s,
                        "menu": list(s["feasiblePaths"]),
                    },
                    target=y,
                    audit=dict(sourceFrame=fr, camera=row["cameraSHA256"]),
                )
                counts[y["reason"]] += 1
            if saved != src["stats"]["motion envelopes"]:
                raise ValueError("Incomplete motion record")
            with (new / "duration.jsonl").open("w") as f:
                for fr in sorted(rows):
                    f.write(json.dumps(rows[fr]) + "\n")
            baseline["stats"]["duration preferences"] = len(rows)
            baseline["mergedCheckedEnvelopes"] = saved
            (new / "summary.json").write_text(json.dumps(baseline, indent=2) + "\n")
        stats[part] = dict(counts)
    (out / "merge.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("envelopes", "reference", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--measured-bends", action="store_true")
    run(**vars(p.parse_args()))
