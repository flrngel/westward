"""Re-run censored high-speed stopping checks without changing the measured choice or traffic."""

import argparse
import json
import shutil
from pathlib import Path

from build import digest
from collect_native_option_clock import run
from fit_native_option_clock import SPLITS


def rerun(source, prior, out, url):
    data = json.loads(source.with_suffix(".result.json").read_text())
    seed = data["seed"]
    if seed not in SPLITS["train"] or seed == 61583:
        raise ValueError("Unregistered training drive")
    root = prior / str(seed)
    receipt = json.loads((root / "complete.json").read_text())
    if not receipt["complete"] or receipt["source"] != digest(source):
        raise ValueError("Invalid physical archive")
    original = [json.loads(l) for l in (root / "examples.jsonl").open()]
    unfinished = {
        r["input"]["frame"]: r["input"]["name"]
        for r in original
        if not r["target"].get("excluded")
        and any(r["target"][k]["proof"]["endSpeed"] >= 0.4 for k in ("hold", "move"))
    }
    if unfinished:
        run(
            source,
            out / "repeat",
            url,
            selector=lambda *_: (len(unfinished), unfinished),
            terminal_ticks=26,
        )
    results = {
        r["input"]["frame"]: r
        for r in (
            map(json.loads, (out / "repeat" / str(seed) / "examples.jsonl").read_text().splitlines())
            if unfinished
            else []
        )
    }
    if set(results) != set(unfinished):
        raise ValueError("Missing remeasurements")
    target = out / "data"
    target.mkdir(exist_ok=True)
    for folder in prior.iterdir():
        if folder.is_dir() and folder != root and not (target / folder.name).exists():
            (target / folder.name).symlink_to(folder.resolve(), target_is_directory=True)
    dest = target / str(seed)
    dest.mkdir(exist_ok=True)
    with (dest / "examples.jsonl").open("w") as f:
        for r in original:
            q = r["input"]
            if q["frame"] in results:
                update = results[q["frame"]]
                if q != update["input"] or update["target"].get("terminalTicks") != 26:
                    raise ValueError("Changed initial decision")
                for name in ("hold", "move"):
                    old = r["target"][name]
                    new = update["target"][name]
                    if {k: v for k, v in old.items() if k != "proof"} != {
                        k: v for k, v in new.items() if k != "proof"
                    }:
                        raise ValueError("Different physical continuation")
                    if (
                        new["proof"]["minimum"] > old["proof"]["minimum"] + 1e-6
                        or new["proof"]["minPerson"] > old["proof"]["minPerson"] + 1e-6
                    ):
                        raise ValueError("Lost an earlier clearance conflict")
                r = update
            f.write(json.dumps(r, allow_nan=False) + "\n")
            shutil.copy2(root / q["image"], dest / q["image"])
    (dest / "complete.json").write_text(json.dumps({**receipt, "extended": sorted(results)}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "prior", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--url", required=True)
    rerun(**vars(p.parse_args()))
