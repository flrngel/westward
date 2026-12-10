"""Train native answer probabilities against the observed teacher pedal and full three-second motion."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from demonstrated_choices import extract
from demonstration_seeds import splits
from drivers.local_vision.following_choice import FILE, FollowingChoice, inputs, enabled
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.visible_lead_forecast import FILE as CALIBRATION
from teacher_queue_returns import sha


def label(m):
    a, b = m["proceed"], m["follow"]
    df, dx = (a[k] - b[k] for k in ("forceError", "endpointError"))
    if df < -0.30 or dx < -0.25:
        return 0
    if df >= -0.15 and dx >= 0.25:
        return 1
    return None


def make(corpus, data, reference):
    data.mkdir(exist_ok=True, parents=True)
    for split, seeds in splits(True).items():
        with (data / f"{split}.jsonl").open("w") as w:
            for seed in seeds:
                folder = corpus / str(seed)
                cert = json.loads((folder / "complete.json").read_text())
                if cert["calibration"] != sha(reference / CALIBRATION):
                    raise ValueError("Different photographic calibration")
                rr = [json.loads(l) for l in (folder / "measured.jsonl").open()]
                if len(rr) != cert["stats"].get("extra choice", 0):
                    raise ValueError("Incomplete camera measurements")
                for r in rr:
                    q = r["input"]
                    if q["seed"] != seed or not enabled(q["menu"], q["state"]):
                        raise ValueError("Invalid signed option")
                    print(json.dumps(dict(input=q, target=r["measured"])), file=w)


def grade(data, model):
    n = Counter()
    for names, h, s, p, m, loc in data:
        y = label(m)
        old = names[int(np.argmax(p))]
        new = names[int(np.argmax(model.predict(names, h, s, p)))] if model else old
        if old not in ("follow", "proceed"):
            assert old == new
            continue
        if y is not None:
            n["labeled"] += 1
            n["correctDelta"] += int((new == "follow") == y) - int(
                (old == "follow") == y
            )
        if new != old:
            n["changes"] += 1
            n["adverseChanges"] += int(y is not None and (new == "follow") != y)
            for k in ("forceError", "endpointError"):
                n[k] += m[old][k] - m[new][k]
    return dict(n)


def fit(corpus, out, reference):
    from sklearn.linear_model import LogisticRegression

    out.mkdir(exist_ok=True, parents=True)
    data = out / "inputs"
    make(corpus, data, reference)
    bb = ManeuverAdapter(reference)
    groups = extract(corpus, data)
    groups = {
        k: [
            (n, h, s, np.asarray(bb.predict(n, h, s, p)), m, loc)
            for n, h, s, p, m, loc in rows
        ]
        for k, rows in groups.items()
    }
    tr = [
        r
        for r in groups["train"]
        if label(r[4]) is not None
        and r[0][int(np.argmax(r[3]))] in ("follow", "proceed")
    ]
    yy = np.asarray([label(m) for _, _, _, _, m, _ in tr])
    report = {
        "eligible": False,
        "examples": {k: len(v) for k, v in groups.items()},
        "signedTrain": dict(Counter(map(str, yy))),
        "validation": [],
    }
    path = out / "report.json"
    if min(len(yy), sum(yy), len(yy) - sum(yy)) < 2:
        path.write_text(json.dumps(report, indent=2))
        return
    hs = np.stack([h / np.linalg.norm(h) for _, h, *_ in tr]).astype("f8")
    ctr = hs.mean(axis=0)
    _, _, vt = np.linalg.svd(hs - ctr, full_matrices=False)
    clusters = [(l[0], l[2] // 300) for *_, l in tr]
    freq = Counter(clusters)
    wt = np.array([1 / freq[k] for k in clusters])
    wt *= len(wt) / wt.sum()
    best = None
    for dims in (2, 4):
        basis = vt[:dims].T
        xx = np.array([inputs(n, h, s, p, ctr, basis) for n, h, s, p, *_ in tr])
        mean, scale = xx.mean(0), np.maximum(xx.std(0), 1e-5)
        for reg in (0.05, 0.25, 1.0):
            clf = LogisticRegression(C=reg, max_iter=300).fit(
                np.clip((xx - mean) / scale, -4, 4), yy, sample_weight=wt
            )
            for margin in (0.15, 0.55, 1.0):
                a = dict(
                    center=ctr,
                    basis=basis,
                    mean=mean,
                    scale=scale,
                    w=np.r_[clf.intercept_, clf.coef_[0]],
                    margin=np.array([margin]),
                )
                a = {k: np.ascontiguousarray(v, dtype="f8") for k, v in a.items()}
                model = FollowingChoice(None, a)
                scores = grade(groups["validation"], model)
                report["validation"].append([dims, reg, margin, scores])
                key = (
                    scores.get("correctDelta", 0),
                    scores.get("endpointError", 0),
                    scores.get("forceError", 0),
                )
                if (
                    key[0] > 0
                    and key[1] > 0
                    and key[2] >= -0.15
                    and scores.get("adverseChanges", 0) == 0
                    and (best is None or key > best[0])
                ):
                    best = (key, a, (dims, reg, margin))
    if best:
        _, a, settings = best
        outck = out / "checkpoint"
        outck.mkdir(exist_ok=True)
        for f in reference.glob("*.safetensors"):
            shutil.copyfile(f, outck / f.name)
        save_file(a, str(outck / FILE))
        reload = ManeuverAdapter(outck)
        model = FollowingChoice(None, a)
        for records in groups.values():
            for n, h, s, p, m, l in records:
                np.testing.assert_allclose(
                    reload.following.predict(n, h, s, p),
                    model.predict(n, h, s, p),
                    atol=1e-10,
                    rtol=0,
                )
        ind = grade(groups["test"], model)
        report.update(
            selected=settings,
            independent=ind,
            verifiedAfterReload=sum(map(len, groups.values())),
            eligible=(
                ind.get("correctDelta", 0) > 0
                and ind.get("adverseChanges", 0) == 0
                and ind.get("endpointError", 0) > 0
                and ind.get("forceError", 0) >= -0.15
            ),
        )
    path.write_text(json.dumps(report, indent=2))
    print(report["eligible"], report["examples"], report["signedTrain"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "out", "reference"):
        p.add_argument(k, type=Path)
    fit(**vars(p.parse_args()))
