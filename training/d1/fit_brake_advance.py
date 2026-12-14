"""Fit measured branch preferences on a frozen native D1 answer slot."""

import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, log_softmax
from drivers.local_vision.maneuver_head import ManeuverAdapter, save_head
from drivers.local_vision.maneuver_features import (
    representation,
    restart_representation,
    RESTART,
    activations,
)
from drivers.local_vision.memory_pressure import (
    require_headroom,
    FOOTPRINT_LIMIT,
    footprint,
)
from check_focus import frozen_model
from local_fit import capture, infer
from decision_dataset import rows


def canon(r):
    # Saturated after two seconds of stable agreement. Match the live state exactly.
    for a in r["state"]["nearbyRoadUsers"]:
        if "rearLampObservation" in a:
            lamp = a["rearLampObservation"]
            lamp["observedForS"] = min(2.0, lamp["observedForS"])
    return r


def extract(corpus, work):
    labels = {
        (s["seed"], s["section"], s["frame"]): s
        for s in json.load(open(work / "paired-labels.json"))
    }
    groups = {}
    model = None
    for seed in (8421, 17389, 29443):
        records = [
            canon(r)
            for r in rows(work / f"inputs-{seed}.jsonl")
            if (seed, r["section"], r["frame"]) in labels
        ]
        key = hashlib.sha256(
            json.dumps(records, separators=(",", ":")).encode()
        ).hexdigest()
        fp = work / f"d1-{seed}-{key[:14]}.npz"
        if not fp.exists():
            if model is None:
                model = frozen_model()
            h = []
            p = []
            with capture(model.engine) as state:
                for i, r in enumerate(records):
                    if i % 16 == 0:
                        require_headroom()
                        if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
                            raise SystemExit("D1 exceeds its local footprint limit")
                    # Only image, onboard state and feasible native query enter the backbone.
                    ans = infer(model, corpus, r)
                    h.append(state["hidden"].copy())
                    p.append([ans["probabilities"][name] for name in r["menu"]])
            np.savez_compressed(fp, h=np.array(h), p=np.array(p))
        data = np.load(fp)
        assert len(data["h"]) == len(records)
        part = []
        for r, h, p in zip(records, data["h"], data["p"], strict=True):
            l = labels[(seed, r["section"], r["frame"])]
            assert r["pixels"] == l["modelViewSHA256"]
            part.append(
                (
                    tuple(r["menu"]),
                    h,
                    r["state"],
                    p,
                    l["label"],
                    l["meters"],
                    l["reason"],
                )
            )
        groups[seed] = part
    return groups


def keyfor(n, st):
    return (
        "restart"
        if n == RESTART
        and st["road"]["occludedSides"]
        and st["road"]["forwardStripSurface"]
        and abs(st["vehicle"]["speedMph"]) < 1.5
        else n
    )


def encode(k, h, s):
    return restart_representation(h, s) if k == "restart" else representation(h, s)


def fit(groups, base, anchors):
    data = {}
    for n, h, s, p, label, weight, reason in groups:
        key = keyfor(n, s)
        z = base.predict(n, h, s, p)
        data.setdefault(key, []).append(
            (
                encode(key, h, s),
                z,
                n.index(label),
                min(2.5, 1.0 + max(0, weight - 1) * 0.22) if label != "yield" else 3.0,
            )
        )
    fitted = {}
    for key, items in data.items():
        if len(items) < 5:
            continue
        # Add the existing representative brake and proceed decisions as functional anchors.
        # Their training targets are the verified predecessor's posterior, not new success labels.
        centers = np.stack([x[0] for x in items])
        g = np.stack([activations(x, centers) for x in centers])
        p = np.stack([x[1] for x in items])
        y = np.eye(2)[[x[2] for x in items]]
        weight = np.array([x[3] for x in items])
        y = 0.90 * y + 0.10 * p
        aa = [
            (encode(key, h, s), base.predict(n, h, s, p))
            for n, h, s, p in anchors
            if keyfor(n, s) == key
        ]
        if aa:
            g = np.r_[g, [activations(x, centers) for x, _ in aa]]
            p = np.r_[p, [v for _, v in aa]]
            y = np.r_[y, [v for _, v in aa]]
            weight = np.r_[weight, np.full(len(aa), 3.0)]
        prior = np.log(np.maximum(1e-10, p))
        gram = g[: len(centers)]
        reg = 0.29

        def obj(flat):
            co = flat.reshape(-1, 2)
            logits = prior + g @ co
            res = gram @ co
            return -np.sum(
                weight[:, None] * y * log_softmax(logits, axis=1)
            ) + 0.5 * reg * np.sum(co * res) + 0.002 * np.sum(co * co), (
                g.T @ (weight[:, None] * (softmax(logits, axis=1) - y))
                + reg * res
                + 0.004 * co
            ).ravel()

        result = minimize(
            obj,
            np.zeros(2 * len(centers)),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 600, "ftol": 1e-11},
        )
        assert (
            np.isfinite(result.fun) and result.fun < obj(np.zeros(len(centers) * 2))[0]
        )
        fitted[key] = (centers, result.x.reshape(-1, 2))
    return fitted


def candidate(base, plus, mix, out):
    heads = dict(base.heads)
    restart = base.restart
    for key, (c, w) in plus.items():
        prev = restart if key == "restart" else heads.get(key)
        new = (np.r_[prev[0], c], np.r_[prev[1], w * mix]) if prev else (c, w * mix)
        if key == "restart":
            restart = new
        else:
            heads[key] = new
    out.mkdir(exist_ok=True, parents=True)
    save_head(out, heads, restart, lane=True)


def score(head, rows):
    counts = dict(n=len(rows), correct=0, unsafeRelease=0, hold=0, gained=0, margin=0.0)
    loss = 0.0
    for n, h, s, p, y, m, reason in rows:
        a = head.predict(n, h, s, p)
        k = n.index(y)
        j = a.argmax()
        counts["correct"] += int(k == j)
        counts["hold"] += int(y == "yield")
        counts["unsafeRelease"] += int(y == "yield" and n[j] != "yield")
        counts["gained"] += int(n[j] != "yield" and y != "yield")
        counts["margin"] += max(0, m) if k == j and y != "yield" else 0
        loss -= np.log(max(1e-10, a[k]))
    counts["loss"] = float(loss / max(1, len(rows)))
    return counts


def run(corpus, work, ref, anchor, west):
    sys.path.insert(0, str(west))
    from choice import features, records

    groups = extract(corpus, work)
    base = ManeuverAdapter(ref)
    anchors = {k: list(features(anchor / k)) for k in ("train", "validation", "test")}
    before = {k: score(base, group) for k, group in groups.items() if k != 29443}
    plus = fit(groups[8421], base, [r[:4] for r in anchors["train"]])
    cand = []
    best = None

    def anchorsLost(h, split):
        total = 0
        for (n, e, s, p, _), target in zip(
            anchors[split], records(anchor / split / "targets.jsonl")
        ):
            if (
                n[base.predict(n, e, s, p).argmax()] == target["label"]
                and n[h.predict(n, e, s, p).argmax()] != target["label"]
            ):
                total += 1
        return total

    for mix in (0.16, 0.3, 0.46, 0.65, 0.85, 1.0):
        path = work / "fit" / ("step-" + str(round(mix * 100)))
        candidate(base, plus, mix, path)
        h = ManeuverAdapter(path)
        s = score(h, groups[17389])
        lost = anchorsLost(h, "validation")
        cand.append(dict(mix=mix, score=s, oldLost=lost))
        if (
            lost
            or s["unsafeRelease"] > before[17389]["unsafeRelease"]
            or s["correct"] < before[17389]["correct"] + 2
            or s["margin"] < before[17389]["margin"] + 4.0
        ):
            continue
        rank = (s["correct"], -s["unsafeRelease"], s["margin"], -s["loss"])
        if not best or rank > best[0]:
            best = rank, path
    report = dict(
        training=before[8421], validation=before[17389], candidates=cand, passed=False
    )
    if best:
        name = best[1]
        h = ManeuverAdapter(name)
        prior = score(base, groups[29443])
        after = score(h, groups[29443])
        lost = anchorsLost(h, "test")
        report.update(
            selected=name.name,
            prior=prior,
            independent=after,
            oldLost=lost,
            passed=bool(
                not lost
                and after["unsafeRelease"] <= prior["unsafeRelease"]
                and after["correct"] >= prior["correct"] + 1
                and after["margin"] >= prior["margin"] + 1.0
            ),
        )
    (work / "fit-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "work", "reference", "anchors", "westward"):
        a.add_argument(k, type=Path)
    run(
        **dict(
            zip(
                ("corpus", "work", "ref", "anchor", "west"),
                vars(a.parse_args()).values(),
            )
        )
    )
