"""Admit additional transition histories only from the same verified full-route teachers."""

import hashlib, json
from collections import Counter
from pathlib import Path
from PIL import Image
from demonstration_seeds import splits
from pacing_windows import schedule


def build(corpus, out, primary, existing):
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for split, seeds in splits(True).items():
        before = {}
        with (existing / (split + ".jsonl")).open() as f:
            for l in f:
                r = json.loads(l)
                i = r["input"]
                before[i["seed"], i["frame"]] = (
                    r["audit"]["camera"],
                    i["state"]["vehicle"],
                )
        counts = Counter()
        seen = set()
        with (out / (split + ".jsonl")).open("w") as dest:
            for seed in seeds:
                c = corpus / f"camera-{seed}"
                s = json.loads((c / "summary.json").read_text())
                ref = json.loads((primary / f"camera-{seed}/summary.json").read_text())
                full = json.loads((corpus / f"{seed}-browser-receipt.json").read_text())
                source = corpus / f"{seed}-source.jsonl"
                with source.open("rb") as f:
                    h = hashlib.file_digest(f, "sha256").hexdigest()
                n = 5 * full["seconds"]
                mask, expected = schedule(source, n)
                if not (
                    s["sampling"] == "full-commute-pedal-transitions-v1"
                    and s["measuredDurationPreferences"]
                    and s["teacherOnly"]
                    and s["goalSeedExcluded"]
                    and s["coverage"] == expected
                    and s["seed"] == ref["seed"] == full["seed"] == seed
                    and n == s["stats"]["ticks"] == s["seconds"] * 5
                    and s["stats"]["photos"] == sum(mask)
                    and full["reachedGoal"]
                    and not full["incident"]
                    and s["sourceTapeSHA256"]
                    == ref["sourceTapeSHA256"]
                    == full["sourceTapeSHA256"]
                    == h
                ):
                    raise ValueError(f"Unverified pacing source for {seed}")
                m = 0
                since = 0
                with (c / "duration.jsonl").open() as f:
                    for l in f:
                        r = json.loads(l)
                        i = r["input"]
                        k = i["frame"]
                        t = r["target"]
                        menu = i["menu"]
                        pairs = {tuple(v) for v in t["pairs"]}
                        key = seed, k
                        m += 1
                        if (
                            i["seed"] != seed
                            or key in seen
                            or k % 12
                            or k // 12 >= n
                            or not mask[k // 12]
                            or r["audit"]["sourceFrame"] != k
                            or not pairs
                            or set(i["state"]["feasiblePaths"]) != set(menu)
                            or set(menu) != set(t["errors"])
                            or not 0.6 <= t["seconds"] <= 3
                            or any(
                                a == b
                                or (b, a) in pairs
                                or a not in menu
                                or b not in menu
                                for a, b in pairs
                            )
                        ):
                            raise ValueError("Inconsistent temporal action pair")
                        seen.add(key)
                        if key in before:
                            # A new sensor history may legitimately have different reconstruction
                            # for a repeated raw exposure. Never count either frame twice.
                            camera, vehicle = before[key]
                            if vehicle != i["state"]["vehicle"]:
                                raise ValueError(
                                    "Repeated physical vehicle measurement changed"
                                )
                            if camera != r["audit"]["camera"]:
                                counts["repeated frame with different pixels"] += 1
                            counts["repeated frame omitted"] += 1
                            continue
                        im = Path(i["image"])
                        if im.parent != Path(c.name) or im.stem != f"{k:07}":
                            raise ValueError("Unexpected D1 image path")
                        with Image.open(corpus / im) as img:
                            if (
                                img.size != (864, 360)
                                or hashlib.sha256(
                                    img.convert("RGB").tobytes()
                                ).hexdigest()
                                != i["pixels"]
                            ):
                                raise ValueError("D1 view changed")
                        dest.write(l)
                        counts[t["reason"]] += 1
                        since += 1
                if not since or m != s["stats"].get("duration preferences", 0):
                    raise ValueError(f"Missing new pace comparisons from {seed}")
        res[split] = dict(counts)
    (out / "coverage.json").write_text(json.dumps(res, indent=2))
    return res
