"""Fit candidate-specific longitudinal clearance on camera strips and reconstructed vehicles."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from drivers.local_vision import clearance_budget as model
from drivers.local_vision import through_interval as renew
from fit_moving_reserve import FLOW_TRAIN
from fit_visual_reserve import NATIVE, TEACHERS, collect, parameters
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingClassifier


def physical(t):
    # Absolute clearance relative to the current ego pose. Only credit a
    # receding boundary if every subsequent measurement agrees. Cap the
    # inferred departure rate at our own speed. This is an offline label.
    g = t["meters"]
    rate = min((d - g) / dt for d, dt in zip(t["future"], (0.2, 0.4, 0.6, 1.0), strict=True))
    return min(g, *t["future"]) + min(max(0.0, rate), t["speed"]) ** 2 / 12


def build(root, out):
    out.mkdir(exist_ok=True, parents=True)
    for native, seeds in ((False, TEACHERS), (True, NATIVE)):
        for seed in seeds:
            k = f"{seed}{'n' if native else 't'}"
            dest = out / (k + ".npz")
            if dest.exists():
                raise FileExistsError(dest)
            a = []
            b = []
            for q, s, t, image in collect(root, seed, native, moving=True):
                x = model.base_features(q, s, image)
                measured = physical(t)
                a.append(np.r_[t["frame"], measured, x])
                for target, required, gain in model.alternatives(q, s):
                    b.append([len(a) - 1, target, required, gain])
            print(k, len(a), len(b), len({i[0] for i in b}), flush=True)
            np.savez(dest, obs=np.vstack(a), actions=np.asarray(b).reshape(-1, 4))


def load(root):
    return {
        k: dict(np.load(root / (k + ".npz")))
        for k in [*(str(s) + "t" for s in TEACHERS), *(str(s) + "n" for s in NATIVE)]
    }


def train(data, keys):
    rows = np.vstack([data[k]["obs"] for k in keys])
    _, depth = rows[:, :2].T
    features = rows[:, 2:]
    v, g = features[:, :2].T
    rng = np.random.default_rng(331)
    base = model.budget(v, 0.0)
    x = []
    y = []
    for need in (
        g + 1,
        g + 4,
        base,
        model.budget(v, 1.56),
        model.budget(v, -1.92),
        base + rng.normal(0, 1.5, len(v)),
    ):
        mask = (need <= 29) & (need >= 3.5)
        x.append(
            np.column_stack((features, need, need - g, need - features[:, 152], need - features[:, 161]))[
                mask
            ]
        )
        y.append((depth >= need + 0.6)[mask])
    return HistGradientBoostingClassifier(
        learning_rate=0.115,
        max_iter=100,
        max_leaf_nodes=12,
        l2_regularization=2.0,
        max_bins=96,
        min_samples_leaf=36,
        early_stopping=False,
        random_state=334,
    ).fit(np.vstack(x), np.concatenate(y))


def evaluate(data, keys, tree, restored=None):
    results = []
    for k in keys:
        obs = data[k]["obs"]
        actions = data[k]["actions"]
        if not len(actions):
            continue
        indices = actions[:, 0].astype(int)
        rows = obs[indices]
        x = [model.input_for(row[2:], need) for row, need in zip(rows, actions[:, 2], strict=True)]
        scores = tree.predict_proba(np.asarray(x))[:, 1]
        if restored is not None:
            np.testing.assert_allclose(
                [model.camera.probability(restored, z) for z in x], scores, atol=1e-12, rtol=0
            )
        results.extend(
            (k, int(f), float(p), float(gain), float(depth - need))
            for (f, depth), (_, _, need, gain), p in zip(rows[:, :2], actions, scores, strict=True)
        )
    return results


def grade(results, threshold):
    selected = {}
    for k, f, score, gain, margin in results:
        if score >= threshold:
            selected.setdefault((k, f), (gain, margin))
    gains = [g for g, m in selected.values()]
    margins = [m for g, m in selected.values()]
    return dict(
        eligible=len({(k, f) for k, f, *_ in results}),
        selected=len(selected),
        negative=sum(m < 0 for m in margins),
        minimum=round(min(margins), 3) if margins else None,
        totalDelta=round(sum(gains), 2),
        seeds=len({k.rstrip("tn") for k, f in selected}),
    )


def coast_rows(sample):
    # The original visual descriptor starts with speed, gap and lead
    # velocity. Feature 139 is the original speed minus the planned speed.
    rows = sample["obs"]
    actions = sample["actions"]
    use = []
    for index, target, *_ in actions:
        x = rows[int(index), 2:]
        use.append(model.coasting(*x[:3], x[139], target))
    return dict(obs=rows, actions=actions[np.asarray(use, dtype=bool)])


def fit(root, parent, out, *, coast=False):
    data = load(root)
    if coast:
        data = {k: coast_rows(v) for k, v in data.items()}
    trainkeys = sorted(FLOW_TRAIN)
    dev = sorted(set(data) - set(trainkeys))
    if {k[:-1] for k in dev} & {k[:-1] for k in trainkeys}:
        raise ValueError("Repeated traffic")
    results = []
    for seed in sorted({k[:-1] for k in trainkeys}):
        training = [k for k in trainkeys if k[:-1] != seed]
        tree = train(data, training)
        results.extend(evaluate(data, [k for k in trainkeys if k[:-1] == seed], tree))
    final = train(data, trainkeys)
    val = evaluate(data, dev, final)
    trials = []
    for cut in (0.90, 0.94, 0.97, 0.98, 0.99, 0.995):
        cv = grade(results, cut)
        trials.append(dict(threshold=cut, cv=cv))
        if cv["selected"] >= 25 and cv["seeds"] >= 3 and cv["minimum"] >= 0.25:
            break
    dev_grade = grade(val, cut)
    passed = bool(
        cut == (model.COAST_THRESHOLD if coast else model.THRESHOLD)
        and cv["selected"] >= 25
        and cv["seeds"] >= 3
        and cv["minimum"] >= 0.25
        and dev_grade["selected"] >= 10
        and dev_grade["seeds"] >= 2
        and not dev_grade["negative"]
    )
    report = dict(
        coast=coast, train=trainkeys, development=dev, trials=trials, validation=dev_grade, passed=passed
    )
    if passed:
        dest = out / "checkpoint"
        dest.mkdir()
        for file in parent.glob("*.safetensors"):
            if file.name in (model.FILE, model.COAST_FILE):
                raise ValueError("Already fitted")
            if file.name != renew.FILE:
                shutil.copy2(file, dest / file.name)
        save_file(
            parameters(final),
            dest / (model.COAST_FILE if coast else model.FILE),
            metadata={
                **model.camera.meta(dest / model.WEIGHTS),
                "schema": model.COAST_SCHEMA if coast else model.SCHEMA,
            },
        )
        setting = renew.load(parent)
        if setting:
            save_file(
                {"setting": np.asarray(setting)},
                dest / renew.FILE,
                metadata={"schema": renew.SCHEMA, "base": renew.identity(dest)},
            )
            if renew.load(dest) != setting:
                raise ValueError("Different renewal policy")
        restored = model.load(dest)
        evaluate(data, trainkeys + dev, final, restored["coast"] if coast else restored)
        report["offered"] = [r for r in val if r[2] >= cut]
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(cv, dev_grade, passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parent", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--coast", action="store_true", help="Restrict deployment to braking with surplus headway"
    )
    args = p.parse_args()
    args.out.mkdir(parents=True)
    build(args.root, args.out / "examples")
    fit(args.out / "examples", args.parent, args.out, coast=args.coast)
