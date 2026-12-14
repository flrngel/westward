"""Fit a native D1 conditional choice on photographed teacher curves and matched physical returns."""

import argparse, json, shutil
from collections import Counter
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from sklearn.linear_model import LogisticRegression
from demonstrated_choices import extract
from demonstration_seeds import splits
from wait_returns import compare, label
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.preview_choice import PreviewChoice, FILE, NAME, vector
from drivers.local_vision.learned_preview import FILE as FOREST
from teacher_queue_returns import sha


def corpus(teacher, causal, data, reference, physical_only, native_tutors=False):
    data.mkdir(parents=True, exist_ok=True)
    by = {k: [] for k in splits(True)}
    registry = {s: k for k, ss in splits(True).items() for s in ss}

    def add(item, root, target, origin):
        if (
            item["seed"] not in registry
            or item["seed"] == 61583
            or NAME not in item["menu"]
        ):
            raise ValueError("Wrong training observation")
        if native_tutors and not item["state"]["feasiblePaths"][NAME].get("paceRange"):
            if origin != "physical":
                raise ValueError(
                    "Tutor source lacks its registered intermediate profile"
                )
            return
        src = root / item["image"]
        name = f"{origin}-{item['seed']}-{item['section']}-{item['frame']}.png"
        link = data / name
        if not link.exists():
            link.symlink_to(src.resolve())
        by[registry[item["seed"]]].append(
            dict(input={**item, "image": name}, target=target)
        )

    if not physical_only:
        for ss in splits(True).values():
            for seed in ss:
                if native_tutors and seed not in (8421, 17389, 29443):
                    continue
                d = teacher / str(seed)
                card = json.loads((d / "complete.json").read_text())
                if card["model"] != sha(reference / FOREST):
                    raise ValueError("Wrong preview on the teacher drive")
                rr = [json.loads(l) for l in (d / "choices.jsonl").open()]
                if len(rr) != card["stats"].get("model exposures", 0):
                    raise ValueError("Partial teacher drive")
                for r in rr:
                    add(
                        r["input"],
                        teacher,
                        dict(
                            source="teacher",
                            cost=r["measured"],
                            motion=r["teacherProgressM"],
                        ),
                        "teacher",
                    )
    adjudicated = Counter()
    for f in sorted((causal / "physical").glob("*.json")):
        if f.name.startswith("geo-"):
            continue
        r = json.loads(f.read_text())
        j = r["job"]
        old = "yield" if j["referenceName"] == "yield" else "reference"
        if (
            j["type"] != "learned_lane_preview"
            or r["modelViewSHA256"] != j["pixels"]
            or r["exposureSHA256"] != j["exposureSHA256"]
        ):
            raise ValueError("Different fork")
        ms = [compare(r["runs"][t][old], r["runs"][t][NAME]) for t in ("2", "8")]
        reason = label(ms)
        # An unsafe reference/clean replacement also matters for supervising safer alternatives.
        if (
            reason is None
            and all(m["status"][1] == "clean" for m in ms)
            and any(m["status"][0] == "incident" for m in ms)
        ):
            reason = "safer replacement"
        adjudicated[reason or "inconclusive"] += 1
        if reason is None:
            continue
        key = f"{j['seed']}-{j['section']}-{j['frame']}"
        item = json.loads((causal / "media" / f"{key}.json").read_text())
        add(
            item,
            causal / "media",
            dict(
                source="physical",
                reference=j["referenceName"],
                reason=reason,
                prefer=reason in ("earlier release", "safer replacement"),
                utility=min([abs(m.get("savedS", 0.0)) for m in ms]),
            ),
            "physical",
        )
    for k, rs in by.items():
        (data / f"{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    return {k: len(v) for k, v in by.items()}, dict(adjudicated)


def evidence(names, p, t):
    j = names.index(NAME)
    i = max((i for i in range(len(names)) if i != j), key=lambda i: p[i])
    old = names[i]
    if t["source"] == "physical":
        if old != t["reference"]:
            return
        return int(t["prefer"]), 2.4 if t["reason"] in (
            "unsafe release",
            "safer replacement",
        ) else min(2.3, 1 + t["utility"] / 9)
    m = t["cost"]
    a, b = m[old], m[NAME]

    def cost(q):
        return q["ade3"] + 0.45 * q["ade1"] + 0.20 * q["force"] + 1.2 * q["steer"]

    advantage = cost(a) - cost(b)
    if t["motion"] < 1.0 and b["forwardM"] > t["motion"] + 1.0:
        return 0, 2.5
    if (
        advantage >= 0.25
        and b["ade3"] + 0.12 < a["ade3"]
        and b["force"] < a["force"] + 1.0
    ):
        return 1, min(2.0, 0.6 + advantage / 2)
    if advantage <= -0.2 or (b["force"] > a["force"] + 1.0 and b["ade1"] > a["ade1"]):
        return 0, min(2.0, 0.7 + abs(advantage) / 2)
    return


def grade(rows, model):
    c = Counter()
    for n, h, s, p, t, l in rows:
        j = n.index(NAME)
        old = int(np.argmax(p)) == j
        new = int(np.argmax(model.predict(n, h, s, p))) == j if model else old
        if old == new:
            continue
        ev = evidence(n, p, t)
        c["changes"] += 1
        if not ev:
            c["unresolved"] += 1
            continue
        y, _ = ev
        gain = 1 if new == y else -1
        c["correctDelta"] += gain
        if t["source"] == "teacher":
            i = max((i for i in range(len(n)) if i != j), key=lambda i: p[i])
            a = t["cost"][n[i]]
            b = t["cost"][NAME]
            c["teacherADEGain"] += (a["ade3"] - b["ade3"]) * (1 if new else -1)
            c["newFalseStart"] += int(
                new and t["motion"] < 1 and b["forwardM"] > t["motion"] + 1
            )
        else:
            c["physicalCorrectDelta"] += gain
            c["newDanger"] += int(
                gain < 0 and t["reason"] in ("unsafe release", "safer replacement")
            )
            if t["utility"]:
                c["savedS"] += gain * t["utility"]
    return dict(c)


def eligible(c):
    return (
        not c.get("newDanger", 0)
        and not c.get("newFalseStart", 0)
        and c.get("correctDelta", 0) > 0
        and c.get("physicalCorrectDelta", 0) >= 0
        and (
            c.get("teacherADEGain", 0) > 0.4
            or c.get("savedS", 0) > 0.5
            or c.get("physicalCorrectDelta", 0) > 0
        )
    )


def train(teacher, causal, out, reference, physical_only, native_tutors=False):
    inp = out / "data"
    counts, signed = corpus(
        teacher, causal, inp, reference, physical_only, native_tutors
    )
    rep = dict(
        counts=counts,
        physicalLabels=signed,
        physicalOnly=physical_only,
        passed=False,
        validation=[],
    )

    def save():
        (out / "report.json").write_text(json.dumps(rep, indent=2))

    if min(counts.values()) < 2:
        save()
        return
    bb = ManeuverAdapter(reference)
    groups = extract(inp, inp)
    groups = {
        k: [
            (n, h, s, np.asarray(bb.predict(n, h, s, p)), t, l)
            for n, h, s, p, t, l in rs
        ]
        for k, rs in groups.items()
    }
    rr = [(r, e) for r in groups["train"] if (e := evidence(r[0], r[3], r[4]))]
    yy = np.asarray([e[0] for _, e in rr])
    rep["signedTrain"] = dict(Counter(map(str, yy)))
    save()
    if sum(yy) < 2 or len(yy) - sum(yy) < 2:
        return
    hs = np.stack([r[1] / max(1e-9, np.linalg.norm(r[1])) for r, _ in rr]).astype("f8")
    center = hs.mean(axis=0)
    _, _, vt = np.linalg.svd(hs - center, full_matrices=False)
    clusters = [(r[4]["source"], r[-1][0], r[-1][1], r[-1][2] // 150) for r, _ in rr]
    freq = Counter(clusters)
    wt = np.array([e[1] / freq[k] for (_, e), k in zip(rr, clusters)])
    wt *= len(wt) / wt.sum()
    best = None
    for dim in (2, 6):
        basis = vt[:dim].T
        x = np.stack(
            [vector(n, h, s, p, center, basis) for (n, h, s, p, _, _), e in rr]
        )
        mean = x.mean(0)
        scale = np.maximum(x.std(0), 0.001)
        x = np.clip((x - mean) / scale, -4, 4)
        for reg in (0.08, 0.45, 1.5):
            clf = LogisticRegression(C=reg, max_iter=350).fit(x, yy, sample_weight=wt)
            for mix in (0.45, 0.8, 1.0):
                arr = {
                    k: np.ascontiguousarray(v, dtype="f8")
                    for k, v in dict(
                        center=center,
                        basis=basis,
                        mean=mean,
                        scale=scale,
                        w=np.r_[clf.intercept_, clf.coef_[0]],
                        mix=[mix],
                    ).items()
                }
                if native_tutors:
                    arr["onlyIntermediate"] = np.ones(1, dtype="u1")
                res = grade(groups["validation"], PreviewChoice(params=arr))
                rep["validation"].append([dim, reg, mix, res])
                key = (
                    res.get("correctDelta", 0),
                    res.get("savedS", 0) + res.get("teacherADEGain", 0),
                    -res.get("unresolved", 0),
                )
                if eligible(res) and (best is None or key > best[0]):
                    best = key, (dim, reg, mix), arr
    if best:
        _, params, arr = best
        d = out / "checkpoint"
        d.mkdir(exist_ok=True)
        for f in reference.glob("*.safetensors"):
            shutil.copyfile(f, d / f.name)
        save_file(arr, str(d / FILE))
        reload = ManeuverAdapter(d)
        candidate = PreviewChoice(params=arr)
        for group in groups.values():
            for n, h, s, p, t, l in group:
                np.testing.assert_allclose(
                    candidate.predict(n, h, s, p),
                    reload.preview.predict(n, h, s, p),
                    rtol=0,
                    atol=1e-10,
                )
        r = grade(groups["test"], candidate)
        rep.update(
            selected=params,
            independent=r,
            passed=eligible(r),
            verifiedAfterReload=sum(counts.values()),
        )
    save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("teacher", "causal", "out", "reference"):
        p.add_argument(k, type=Path)
    p.add_argument("--physical-only", action="store_true")
    p.add_argument("--native-tutors", action="store_true")
    train(**vars(p.parse_args()))
