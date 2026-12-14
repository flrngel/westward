"""Train and test D1 lane choices on matched physical and native continuations."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from demonstrated_choices import extract
from fit_lane_decisions import SEEDS, assemble, build, fit
from safetensors.numpy import save_file

from drivers.local_vision.lane_decisions import FILE, SCHEMA, actions, predict
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter


def arm(result, seconds):
    hits = result["incidents"]
    if len(hits) != 6 or not all(v >= 0 for v in hits):
        raise ValueError("Incomplete incident channels")
    ok = (
        not any(hits)
        and result["ticks"] == 5 * seconds
        and result["consistentRoute"]
        and not result.get("censored")
        and result["nativeContinuationCalls"] > 0
    )
    return {
        "incident": bool(any(hits)),
        "valid": bool(ok),
        "progress": result["routeMeters"] if ok else None,
    }


def native_dataset(corpus, out, reference):
    out.mkdir(parents=True, exist_ok=True)
    sets = {k: [] for k in SEEDS}
    digest = hashlib.sha256((reference / WEIGHTS).read_bytes()).hexdigest()
    seen = set()
    for f in sorted(corpus.glob("*/*/native.json")):
        r = json.loads(f.read_text())
        if not r["matched"]:
            continue
        if (
            not r["freshObservations"]
            or r["horizonSeconds"] != 60
            or r["checkpoint"] != {WEIGHTS: digest}
        ):
            raise ValueError("Incompatible native trial")
        a = json.loads((f.parent / "observation.json").read_text())
        loc = a["seed"], a["section"], a["frame"]
        if (
            loc in seen
            or list(loc) != [r["seed"], r["section"], r["frame"]]
            or r["pixels"] != a["pixels"]
        ):
            raise ValueError("Unaligned or duplicated native trial")
        seen.add(loc)
        split = next(k for k, seeds in SEEDS.items() if a["seed"] in seeds)
        through, shifts = actions(a["menu"], a["state"])
        if (
            r["keep"] not in through
            or set(shifts) != set(r["shifts"])
            or set(r["arms"]) != {*shifts, r["keep"]}
        ):
            raise ValueError("Incomplete native menu")
        keep = arm(r["arms"][r["keep"]], 60)
        pairs = {}
        for name in shifts:
            other = arm(r["arms"][name], 60)
            pairs[name] = {
                "keep": keep,
                "shift": other,
                "keepName": r["keep"],
                "delta": other["progress"] - keep["progress"]
                if other["valid"] and keep["valid"]
                else None,
            }
        sets[split].append({"input": a, "target": {"arms": pairs}})
    for k, rows in sets.items():
        (out / (k + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {k: len(v) for k, v in sets.items()}


def arm_for(name, ys, pair, through, native):
    if name in ys:
        return ys[name]["shift"]
    if (native and name == pair["keepName"]) or (not native and name in through):
        return pair["keep"]
    return None


def assess(rows, model, native):
    result = {
        "changed": 0,
        "unmeasured": 0,
        "newlyUnsafe": 0,
        "rescued": 0,
        "materialLosses": 0,
        "metres": 0.0,
        "sites": 0,
        "seeds": 0,
    }
    sites = set()
    for n, h, s, prior, ys, loc in rows:
        before = n[int(np.argmax(prior))]
        after = n[int(np.argmax(predict(n, h, s, prior, model)))]
        if before == after:
            continue
        result["changed"] += 1
        through, _ = actions(n, s)
        pair = ys.get(after, ys.get(before))
        if pair is None:
            result["unmeasured"] += 1
            continue

        a, b = [arm_for(name, ys, pair, through, native) for name in (before, after)]
        if a is None or b is None:
            result["unmeasured"] += 1
        elif b["incident"] and not a["incident"]:
            result["newlyUnsafe"] += 1
        elif a["incident"] and b["valid"]:
            result["rescued"] += 1
            sites.add(loc[:2])
        elif a["valid"] and b["valid"]:
            delta = b["progress"] - a["progress"]
            result["materialLosses"] += int(delta < -6)
            result["metres"] += delta
            if delta > 1:
                sites.add(loc[:2])
        else:
            result["unmeasured"] += 1
    result.update(sites=len(sites), seeds=len({s for s, _ in sites}))
    return result


def passes(metrics):
    return all(
        r["newlyUnsafe"] == r["unmeasured"] == r["materialLosses"] == 0
        and (r["metres"] > (2 if k == "native" else 12) or r["rescued"] > 0)
        and r["seeds"] >= (1 if k == "native" else 2)
        for k, r in metrics.items()
    )


def run(physical, native, out, reference):
    out.mkdir(exist_ok=True, parents=True)
    sizes = {
        "physical": build(physical, out / "physical"),
        "native": native_dataset(native, out / "native", reference),
    }
    report = {"passed": False, "sizes": sizes, "validationSearch": []}

    def save():
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    if min(sizes["native"].values()) < 2 or sizes["native"]["train"] < 4:
        report["reason"] = "Too few matched native continuations"
        save()
        return
    base = ManeuverAdapter(reference)
    sub = {
        k: extract(root, out / k)
        for k, root in (("physical", physical), ("native", native))
    }
    rows = {
        k: {s: assemble(rr, base) for s, rr in splits.items()}
        for k, splits in sub.items()
    }
    best = None
    train = rows["physical"]["train"] + rows["native"]["train"]
    # Give each continuation type equal weight and each traffic seed within
    # that type equal weight, independent of how many legal passes it offered.
    weights = []
    for group in (rows["physical"]["train"], rows["native"]["train"]):
        frequencies = Counter(r[-1][0] for r in group)
        weights.extend(1.0 / (len(frequencies) * frequencies[r[-1][0]]) for r in group)
    model = fit(train, weights)

    def measured(s):
        return {k: assess(d[s], model, k == "native") for k, d in rows.items()}

    for risk in (0.12, 0.30, 0.50):
        for gain in (4.0, 15.0, 32.0, 60.0):
            model["criteria"] = np.array([risk, gain, 6.0])
            metrics = measured("validation")
            report["validationSearch"].append(
                {"criteria": model["criteria"].tolist(), "metrics": metrics}
            )
            key = (metrics["native"]["metres"], metrics["physical"]["metres"], -risk)
            if passes(metrics) and (best is None or key > best[0]):
                best = key, model["criteria"].copy()
    if best:
        _, model["criteria"] = best
        metrics = measured("test")
        report.update(
            criteria=model["criteria"].tolist(),
            independent=metrics,
            passed=passes(metrics),
        )
        if report["passed"]:
            ck = out / "checkpoint"
            ck.mkdir(exist_ok=True)
            ref = ck / WEIGHTS
            shutil.copy2(reference / WEIGHTS, ref)
            save_file(
                {k: np.ascontiguousarray(v, "f8") for k, v in model.items()},
                ck / FILE,
                metadata={
                    "schema": SCHEMA,
                    "parent": hashlib.sha256(ref.read_bytes()).hexdigest(),
                },
            )
            reloaded = ManeuverAdapter(ck)
            count = 0
            for splits in sub.values():
                for split in ("validation", "test"):
                    for n, h, s, p, *_ in splits[split]:
                        np.testing.assert_allclose(
                            reloaded.predict(n, h, s, p),
                            predict(n, h, s, base.predict(n, h, s, p), model),
                            rtol=1e-8,
                        )
                        count += 1
            report["verifiedAfterReload"] = count
    save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("physical", "native", "out", "reference"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
