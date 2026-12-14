"""Restrict an independently trained wait head to camera-confirmed green queues and verify its predictions."""

import argparse, hashlib, json, shutil
from collections import Counter
from pathlib import Path
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
import extract_fresh_choices
from fit_commute_preferences import SAFETY
from drivers.local_vision.maneuver_head import ManeuverAdapter, WEIGHTS
from drivers.local_vision.action_values import FILE, green_queue_wait


def run(parent, source, out, pairs):
    out.mkdir(parents=True, exist_ok=True)
    with safe_open(source / FILE, framework="numpy") as f:
        metadata = f.metadata()
        w = {n: f.get_tensor(n) for n in f.keys()}
    if (
        metadata.get("scope") != "reference wait"
        or (parent / WEIGHTS).read_bytes() != (source / WEIGHTS).read_bytes()
    ):
        raise ValueError("Require a fitted wait specialist and the exact native parent")
    if any(p.name not in (FILE, WEIGHTS) for p in source.glob("*.safetensors")):
        raise ValueError("Unexpected additional adaptation")
    ck = out / "checkpoint"
    ck.mkdir(exist_ok=True)
    shutil.copy2(source / WEIGHTS, ck / WEIGHTS)
    save_file(w, ck / FILE, metadata={**metadata, "scope": "observed green queue"})
    base, trained, narrow = map(ManeuverAdapter, (parent, source, ck))
    stats = Counter()

    def no_model(*args, **kwargs):
        raise ValueError("Missing a verified prior D1 activation")

    extract_fresh_choices.frozen_model = no_model
    for media, ds in pairs:
        for part, rr in extract_fresh_choices.extract(media, ds).items():
            for names, h, state, p, y, loc in rr:
                if loc[0] == 61583:
                    raise ValueError("No goal-seed samples")
                old = np.asarray(base.predict(names, h, state, p))
                q = np.asarray(narrow.predict(names, h, state, p))
                yes = green_queue_wait(names, old, state)
                expected = trained.predict(names, h, state, p) if yes else old
                np.testing.assert_allclose(q, expected, atol=1e-8, rtol=1e-8)
                before, after = names[int(old.argmax())], names[int(q.argmax())]
                stats[f"{part} compared"] += 1
                if yes:
                    stats[f"{part} eligible"] += 1
                if before == after:
                    continue
                if not yes:
                    raise ValueError("Changed unrelated D1 decision")
                stats[f"{part} choice changes"] += 1
                if (
                    before == "yield"
                    and y.get("reason") in SAFETY
                    and y.get("label") == "yield"
                ):
                    raise ValueError("Lost a measured protective wait")
    (out / "audit.json").write_text(
        json.dumps(
            dict(
                complete=True,
                sourceSHA256=hashlib.sha256((source / FILE).read_bytes()).hexdigest(),
                stats=dict(stats),
                interpretation="The narrowed scope requires independent closed-loop testing.",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "source", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pairs", type=Path, nargs=2, action="append", required=True)
    run(**vars(p.parse_args()))
