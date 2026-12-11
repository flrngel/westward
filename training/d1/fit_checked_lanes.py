"""Post-train native D1 on checked early passes with sustained paired physical advantage."""

import argparse, hashlib, json, shutil
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from demonstrated_choices import extract
from demonstration_seeds import splits
from fit_lane_decisions import fit, assemble
from drivers.local_vision.lane_decisions import FILE, SCHEMA, predict
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.maneuver_features import WEIGHTS
from teacher_queue_returns import sha


def grade(rows, params):
    q = dict(
        cases=len(rows),
        changed=0,
        offeredShiftWins=0,
        offeredShiftLosses=0,
        unknownSelected=0,
        unsafeSelected=0,
        unknownChanges=0,
        advantageVsStay=0.0,
        advantageVsParent=0.0,
        saferChanges=0,
    )
    sites = set()
    for names, h, s, p, branches, loc in rows:
        i = names[int(np.argmax(p))]
        j = names[int(np.argmax(predict(names, h, s, p, params)))]
        if j != i:
            q["changed"] += 1
        if j in branches:
            b = branches[j]
            if b["shift"]["incident"]:
                q["unsafeSelected"] += 1
            elif not b["shift"]["valid"]:
                q["unknownSelected"] += 1
            elif b["delta"] is not None:
                q["advantageVsStay"] += b["delta"]
                if b["delta"] > 6:
                    q["offeredShiftWins"] += 1
                    sites.add((loc[0], loc[2] // 600))
                if b["delta"] < -6:
                    q["offeredShiftLosses"] += 1
            elif b["keep"]["incident"]:
                q["saferChanges"] += 1
            else:
                q["unknownSelected"] += 1
        if i == j:
            continue
        if i == "yield" or j == "yield" or i == "creep" or j == "creep":
            q["unknownChanges"] += 1
            continue

        def value(n):
            if n in branches:
                return branches[n]["delta"]
            if n in ("proceed", "follow", "slow_for_traffic"):
                return 0.0

        a, b = value(i), value(j)
        if a is None or b is None:
            q["unknownChanges"] += 1
        else:
            q["advantageVsParent"] += b - a
    q["winningWindows"] = len(sites)
    return q


def good(q):
    return (
        q["winningWindows"] >= 2
        and q["advantageVsStay"] >= 12
        and q["advantageVsParent"] >= 0
        and not q["unsafeSelected"]
        and not q["unknownSelected"]
        and q["offeredShiftWins"] > q["offeredShiftLosses"]
    )


def train(cams, measured, parent, out):
    d = out / "data"
    d.mkdir(exist_ok=True, parents=True)
    counts = {}
    directions = {}
    for group, seeds in splits(True).items():
        rr = []
        seen = set()
        pos = neg = 0
        for seed in seeds:
            f = measured / str(seed) / "cases.jsonl"
            card = json.loads((f.parent / "receipt.json").read_text())
            if card["partial"] or card["seed"] != seed or card["cases"] != sha(f):
                raise ValueError("Incomplete lane source")
            for l in f.open():
                z = json.loads(l)
                i = z["input"]
                k = (seed, i["frame"] // 600)
                v = z["target"]["arms"]
                if k in seen or i["seed"] != seed:
                    raise ValueError("Overlapping lane decision")
                seen.add(k)
                rr.append(z)
                pos += sum(
                    b["delta"] is not None and b["delta"] > 6 for b in v.values()
                )
                neg += sum(
                    b["delta"] is not None and b["delta"] < -6 for b in v.values()
                )
        counts[group] = len(rr)
        directions[group] = [pos, neg]
        (d / f"{group}.jsonl").write_text("".join(json.dumps(v) + "\n" for v in rr))
    report = dict(passed=False, cases=counts, signed=directions)

    def write():
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))

    if min(counts.values()) < 3 or min(directions["train"]) < 2:
        report["reason"] = (
            "Too few independently measured useful and harmful lane changes"
        )
        write()
        return
    raw = extract(cams, d)
    base = ManeuverAdapter(parent)
    rows = {g: assemble(v, base) for g, v in raw.items()}
    model = fit(rows["train"])
    val = []
    best = None
    for risk in (0.12, 0.3, 0.5, 0.7):
        for gain in (1.0, 8.0, 18.0, 38.0, 60.0):
            model["criteria"] = np.array([risk, gain, 6.0])
            q = grade(rows["validation"], model)
            val.append([risk, gain, q])
            key = (
                q["advantageVsParent"],
                q["advantageVsStay"],
                q["winningWindows"],
                -risk,
            )
            if good(q) and (best is None or key > best[0]):
                best = key, model["criteria"].copy()
    report["validation"] = val
    if best:
        model["criteria"] = best[1]
        ck = out / "checkpoint"
        ck.mkdir(exist_ok=True)
        for f in parent.glob("*.safetensors"):
            shutil.copy2(f, ck / f.name)
        save_file(
            {k: np.ascontiguousarray(a, "f8") for k, a in model.items()},
            str(ck / FILE),
            metadata={"schema": SCHEMA, "parent": sha(ck / WEIGHTS)},
        )
        reloaded = ManeuverAdapter(ck)
        n = 0
        for group, examples in raw.items():
            for rawrow, row in zip(examples, rows[group], strict=True):
                ns, h, s, p, *_ = rawrow
                expected = predict(ns, h, s, row[3], model)
                np.testing.assert_allclose(
                    reloaded.predict(ns, h, s, p), expected, atol=1e-9, rtol=0
                )
                n += 1
        g = grade(rows["test"], model)
        report.update(
            passed=good(g),
            independent=g,
            selected=best[1].tolist(),
            verifiedAfterReload=n,
        )
    write()
    print(counts, directions, report["passed"], report.get("independent"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("cams", "measured", "parent", "out"):
        p.add_argument(n, type=Path)
    train(**vars(p.parse_args()))
