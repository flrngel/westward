"""Train and replay a visual range check on paired D1 pictures and swept clearances."""

import argparse
import gzip
import hashlib
import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS
from fit_pacing_residual import EXTRA_EVALUATION, paired_sweeps
from measure_corridor import SECTIONS, TEACHERS, camera_source
from PIL import Image
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from drivers.local_vision import visual_reserve as model
from drivers.local_vision.maneuver_features import WEIGHTS

TRAIN = ("8421t", "11003t", "152003t", "152009t", "11003n")
NATIVE = (11003, *SECTIONS, *DEPTH_SECTIONS, *EXTRA_EVALUATION)


def collect(root, seed, native, *, moving=False):
    if seed == 61583 or seed not in (NATIVE if native else TEACHERS):
        raise ValueError("Unregistered traffic")
    extra = {**DEPTH_SECTIONS, **EXTRA_EVALUATION}
    src = (
        (root / extra[seed]).with_suffix(".jsonl")
        if seed in extra
        else camera_source(root, seed, native)[0]
    )
    if native:
        with src.open() as f:
            hashes = {r["observationFrame"]: r["inputSHA256"] for r in map(json.loads, f)}
    else:
        with gzip.open(src) as f:
            hashes = {r["frame"]: r["pixels"] for r in map(json.loads, f)}
    with ZipFile(src.with_suffix(".inputs.zip")) if native else nullcontext() as images:
        for packet, scene, y in paired_sweeps(root, seed, native, balanced=True):
            if y["speed"] < 1 or not 3.5 < y["raw"] < 29:
                continue
            f = y["frame"]
            if native:
                raw = images.read(f"{f:07}.jpg")
                if hashlib.sha256(raw).hexdigest() != hashes[f]:
                    raise ValueError("Changed input image")
                main, narrow = model.crop(raw)
            else:
                with Image.open(src.parent / f"{f:07}.png") as img:
                    if hashlib.sha256(img.tobytes()).hexdigest() != hashes[f]:
                        raise ValueError("Changed D1 view")
                    main = np.asarray(img.crop((0, 48, 312, 224)))
                    narrow = np.asarray(img.crop((468, 48, 624, 136)))
            x = model.image_features(
                main, narrow, packet["vision"], packet["vehicle"], scene["plans"][1]["path"]
            )
            if moving:
                yield packet, scene, y, x
                continue
            alt = model.inspect(packet, scene)
            depth = alt[-1] if alt else 0.0
            yield np.r_[f, min(y["meters"], *y["future"]), depth, x]


def fit(data, keys, width=137):
    a = np.vstack([data[k] for k in keys])
    x = a[:, 3 : 3 + width]
    y = a[:, 1] > np.minimum(28.0, a[:, 4] + 6)
    tree = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.13,
        max_leaf_nodes=12,
        l2_regularization=1.0,
        max_bins=96,
        min_samples_leaf=25,
        early_stopping=False,
        random_state=101,
    )
    return tree.fit(x, y)


def parameters(tree):
    w = np.zeros((100, 23, 5))
    w[:, :, 0] = -1.0
    for i, (t,) in enumerate(tree._predictors):
        for j, n in enumerate(t.nodes):
            if n["is_leaf"]:
                w[i, j, -1] = n["value"]
            else:
                w[i, j, :4] = [n["feature_idx"], n["num_threshold"], n["left"], n["right"]]
    return {"nodes": w, "bias": np.atleast_1d(tree._baseline_prediction.ravel())}


def assess(data, keys, tree, small=None, restored=None):
    a = np.vstack([data[k] for k in keys])
    x = a[:, 3:]
    p = tree.predict_proba(x)[:, 1]
    if restored is not None:
        np.testing.assert_allclose([model.probability(restored, row) for row in x], p, atol=1.0e-12, rtol=0)
    use = (p > 0.91) & (a[:, 2] > 0)
    margin = a[:, 1] - a[:, 2]
    record = {
        "rows": len(a),
        "proposed": int(use.sum()),
        "short": int((use & (margin < 0)).sum()),
        "minimumMarginM": round(float(margin[use].min()), 3) if use.any() else None,
    }
    if small is not None:
        y = a[:, 1] > np.minimum(28.0, a[:, 4] + 6)
        record.update(
            geometryAUC=round(float(roc_auc_score(y, small.predict_proba(x[:, :25])[:, 1])), 5),
            withImagesAUC=round(float(roc_auc_score(y, p)), 5),
        )
    return record


def train(cache, parent, out):
    out.mkdir(exist_ok=True, parents=True)
    data = {}
    for k, n in [(s, False) for s in TEACHERS] + [(s, True) for s in NATIVE]:
        key = f"{k}{'n' if n else 't'}"
        data[key] = np.load(cache / (key + ".npz"))["r"]
        if data[key].shape[1] != 140 or not np.isfinite(data[key]).all():
            raise ValueError("Invalid camera features")
    val = [k for k in data if k.endswith("t") and k not in TRAIN]
    test = [k for k in data if k.endswith("n") and k not in TRAIN]
    cv = {}
    for seed in sorted({k[:-1] for k in TRAIN}):
        omitted = [k for k in TRAIN if k[:-1] == seed]
        cv[seed] = assess(data, omitted, fit(data, [k for k in TRAIN if k not in omitted]))
    tree = fit(data, TRAIN)
    small = fit(data, TRAIN, 25)
    weights = out / model.FILE
    save_file(parameters(tree), str(weights), metadata=model.meta(parent / WEIGHTS))
    restored = model.load(weights, parent / WEIGHTS)
    report = {
        name: assess(data, keys, tree, small, restored)
        for name, keys in [("train", TRAIN), ("development", val), ("native", test)]
    }
    ok = (
        all(not r["short"] for r in [*cv.values(), *report.values()])
        and sum(r["proposed"] for r in cv.values()) >= 20
        and report["native"]["proposed"] >= 5
        and all(report[k]["withImagesAUC"] > report[k]["geometryAUC"] for k in ("development", "native"))
    )
    report.update(cv=cv, passed=ok, trainTraffic=TRAIN, nativeTraffic=test, developmentTraffic=val)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)
    if ok:
        if len(list(parent.glob("*.safetensors"))) != 1:
            raise ValueError("Use the original maneuver head")
        dest = out / "checkpoint"
        dest.mkdir()
        for file in (parent / WEIGHTS, weights):
            shutil.copy2(file, dest / file.name)
        model.load(dest / model.FILE, dest / WEIGHTS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cache = args.out / "examples"
    cache.mkdir(exist_ok=True, parents=True)
    for k, n in [(s, False) for s in TEACHERS] + [(s, True) for s in NATIVE]:
        key = f"{k}{'n' if n else 't'}"
        samples = list(collect(args.root, k, n))
        print(key, len(samples), flush=True)
        np.savez(cache / (key + ".npz"), r=samples)
    train(cache, args.parent, args.out)
