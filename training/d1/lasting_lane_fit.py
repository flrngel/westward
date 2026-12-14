"""Use matched three-minute lane outcomes to train and qualify a conditional D1 head."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from demonstrated_choices import extract
from fit_lane_decisions import SEEDS, assemble, build, fit
from native_lane_fit import assess
from safetensors.numpy import save_file

from drivers.local_vision.lane_decisions import FILE, SCHEMA, actions, predict
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter


def endpoint(a, change):
    bad = any(a.get(k) for k in ("off", "red", "disabled", "collisions", "contacts"))
    valid = (
        not bad
        and not a.get("invalid")
        and a.get("frames") == 10800
        and (not change or a["settled"])
    )
    return {
        "incident": bool(bad),
        "valid": bool(valid),
        "progress": a["progress"] if valid else None,
    }


def timing(a, b):
    # Restricted time to the same future points in the second half of the
    # covered distance. The censoring time is the measured three-minute limit.
    x, y = a["milestones"], b["milestones"]
    for seq in (x, y):
        if any(not 0 <= v <= 180 for v in seq) or sorted(seq) != seq:
            raise ValueError("Invalid milestone times")
    n = max(len(x), len(y))
    if n < 2:
        return 0.0
    indices = range(n // 2, n)
    return float(
        np.median(
            [
                (x[i] if i < len(x) else 180) - (y[i] if i < len(y) else 180)
                for i in indices
            ]
        )
    )


def attach(rows, receipts):
    groups = {s: [] for s in SEEDS}
    for split, records in rows.items():
        for n, h, s, p, ys, loc in records:
            seed, section, frame = loc
            f = receipts / f"{seed}-{section}" / f"{frame:05}" / "long.json"
            if not f.exists():
                continue
            q = json.loads(f.read_text())
            if not q["matched"]:
                continue
            if (
                (q["seed"], q["section"], q["frame"]) != loc
                or q["horizonSeconds"] != 180
                or set(q["arms"]) != set(ys)
            ):
                raise ValueError("Unmatched three-minute lane options")
            pairs = {}
            for name, arm in q["arms"].items():
                a, b = endpoint(arm["keep"], False), endpoint(arm["shift"], True)
                ready = a["valid"] and b["valid"]
                seconds = timing(arm["keep"], arm["shift"]) if ready else None
                pairs[name] = {
                    "keep": a,
                    "shift": b,
                    "seconds": seconds,
                    "delta": (b["progress"] - a["progress"]) if ready else None,
                }
            groups[split].append((n, h, s, p, pairs, loc))
    return groups


def evaluate(rows, m, long=False):
    out = assess(rows, m, False)
    if long:
        out["seconds"] = 0.0
        for n, h, s, p, ys, _ in rows:
            a, b = n[int(np.argmax(p))], n[int(np.argmax(predict(n, h, s, p, m)))]
            if a == b:
                continue
            through, _ = actions(n, s)
            # No time credit for an unmeasured or unsafe pair.
            pair = ys.get(b, ys.get(a))
            if not pair or pair["seconds"] is None:
                continue
            if a in through and b in ys:
                out["seconds"] += ys[b]["seconds"]
            if b in through and a in ys:
                out["seconds"] -= ys[a]["seconds"]
    return out


def eligible(metrics):
    return (
        all(z["newlyUnsafe"] == z["unmeasured"] == 0 for z in metrics.values())
        and metrics["short"]["metres"] > 0
        and metrics["short"]["seeds"] >= 1
        and metrics["long"]["metres"] >= 0
        and metrics["long"]["seeds"] >= 1
        and (metrics["long"]["seconds"] > 1.5 or metrics["long"]["rescued"] > 0)
    )


def run(corpus, receipts, out, reference, forecast=None):
    out.mkdir(parents=True, exist_ok=True)
    data = out / "dataset"
    build(corpus, data)
    raw = extract(corpus, data)
    base = ManeuverAdapter(reference)
    short = {k: assemble(rr, base) for k, rr in raw.items()}
    long = attach(short, receipts)
    report = {
        "passed": False,
        "longPairs": {k: len(v) for k, v in long.items()},
        "validationSearch": [],
    }

    def save():
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    if any(len(v) < 2 for v in long.values()) or len(long["train"]) < 5:
        report["reason"] = "Too few independent long comparisons"
        save()
        return
    # An unavailable long target has no invented value. Keep its completion
    # label and keep short returns in metres. Express a lasting time benefit
    # as value at a common 5 m/s reference speed across both lanes.
    train = []
    weights = []
    for i, rr in enumerate((short["train"], long["train"])):
        counts = Counter(r[-1][0] for r in rr)
        for n, h, s, p, ys, loc in rr:
            targets = (
                {
                    name: {
                        **v,
                        "delta": None if v["seconds"] is None else 5 * v["seconds"],
                    }
                    for name, v in ys.items()
                }
                if i
                else ys
            )
            train.append((n, h, s, p, targets, loc))
            weights.append(1 / (counts[loc[0]] * len(counts)))
    expected = None
    if forecast is not None:
        from drivers.local_vision.lane_flow import pack

        expected = pack(json.loads(forecast.read_text()))
        report["flowForecastSHA256"] = hashlib.sha256(forecast.read_bytes()).hexdigest()
    model = fit(train, weights, expected)

    def evaluate_split(k):
        return {
            "short": evaluate(short[k], model),
            "long": evaluate(long[k], model, True),
        }

    best = None
    for risk in (0.12, 0.30, 0.50):
        for benefit in (4.0, 15.0, 32.0, 60.0):
            model["criteria"] = np.array([risk, benefit, 6.0])
            outc = evaluate_split("validation")
            report["validationSearch"].append(
                {"criteria": model["criteria"].tolist(), "outcome": outc}
            )
            key = (outc["long"]["seconds"], outc["short"]["metres"], -risk)
            if eligible(outc) and (best is None or key > best[0]):
                best = key, model["criteria"].copy()
    if best:
        model["criteria"] = best[1]
        z = evaluate_split("test")
        report.update(
            selected=model["criteria"].tolist(), independent=z, passed=eligible(z)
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
            for k in ("validation", "test"):
                for n, h, s, p, *_ in raw[k]:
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
    for name in ("corpus", "receipts", "out", "reference"):
        p.add_argument(name, type=Path)
    p.add_argument("--forecast", type=Path)
    run(**vars(p.parse_args()))
