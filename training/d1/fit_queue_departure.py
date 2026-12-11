"""Learn a close-range queue-motion certificate and test unchanged thresholds on held-out traffic."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from safetensors.numpy import save_file, load_file
from demonstration_seeds import splits
from drivers.local_vision.queue_departure import departure_probability


def score(groups, model, threshold):
    counts = Counter()
    useful = set()
    for seed, (x, y) in groups.items():
        z = departure_probability(x, model)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite camera certificate")
        predicted = (z >= threshold) & (x[:, 2] >= 2.95) & (x[:, 2] <= 4.7)
        matched = y[:, 3].astype(bool)
        moving = matched & (y[:, 1] >= 0.35) & (y[:, 2] >= 2.7)
        opportunities = y[:, 4].astype(bool)
        use = predicted & opportunities
        for fr in y[use & moving, 0]:
            useful.add((seed, int(fr) // 600))
        counts.update(
            photos=len(y),
            eligible=int(opportunities.sum()),
            moving=int((moving & opportunities).sum()),
            released=int(use.sum()),
            bad=int((use & ~moving).sum()),
            still=int((use & (y[:, 1] < 0.15)).sum()),
            wrongBody=int((use & ~matched).sum()),
        )
    return dict(**counts, distinctGroups=len(useful))


def run(data, out):
    out.mkdir(exist_ok=True, parents=True)
    groups = {}
    for name, seeds in splits(True).items():
        groups[name] = {}
        for seed in seeds:
            with np.load(data / f"{seed}.npz", allow_pickle=False) as d:
                x, y = d["x"], d["y"]
            if len(y) == 0 or len(y) != len(x) or np.any(np.diff(y[:, 0]) <= 0):
                raise ValueError("Missing or duplicate real camera sample")
            groups[name][seed] = (x, y)
    train = groups["train"]
    rr = list(train.items())
    xx = np.vstack([a for s, (a, b) in rr])
    yy = np.vstack([b for s, (a, b) in rr])
    ss = np.concatenate([np.full(len(b), s) for s, (a, b) in rr])
    center = np.median(xx, axis=0)
    scale = np.maximum(
        0.06, np.quantile(xx, 0.85, axis=0) - np.quantile(xx, 0.15, axis=0)
    )
    x = np.clip((xx - center) / scale, -4.0, 4.0)
    x = np.column_stack([np.ones(len(x)), x, np.minimum(2.0, np.maximum(x, 0.0))])
    y = ((yy[:, 1] >= 0.5) & (yy[:, 2] >= 2.8) & (yy[:, 3] > 0)).astype(float)
    # Equalize independent trips and reduce the influence of single lengthy stopped queues.
    mult = Counter(zip(ss, (yy[:, 0] // 600).astype(int)))
    w = np.array([1 / np.sqrt(mult[s, int(f) // 600]) for s, f in zip(ss, yy[:, 0])])
    best = None
    validation = []
    for reg in (0.004, 0.025, 0.12):
        coeffs = []
        for omitted in train:
            weights = w.copy()
            weights[ss == omitted] = 0
            for s in set(ss) - {omitted}:
                weights[ss == s] /= weights[ss == s].sum()
            weights /= weights.sum()

            def loss(b):
                z = x @ b
                pen = b.copy()
                pen[0] = 0
                return weights @ (np.logaddexp(0, z) - y * z) + 0.5 * reg * (
                    pen @ pen
                ), x.T @ (weights * (expit(z) - y)) + reg * pen

            fitted = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
            if not fitted.success:
                raise ValueError(fitted.message)
            coeffs.append(fitted.x)
        model = dict(center=center, scale=scale, w=np.asarray(coeffs))
        for cutoff in (0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 0.97):
            q = score(groups["validation"], model, cutoff)
            validation.append([reg, cutoff, q])
            key = (q["distinctGroups"], q["released"], cutoff)
            if (
                q["distinctGroups"] >= 3
                and not q["bad"]
                and (best is None or key > best[0])
            ):
                best = key, model, cutoff, reg
    report = dict(
        passed=False,
        validation=validation,
        trainingPhotos=len(y),
        independentSeeds=list(groups["test"]),
    )
    if best:
        _, model, cutoff, reg = best
        model["threshold"] = np.array([cutoff])
        file = out / "queue-departure.safetensors"
        save_file(model, str(file), metadata={"schema": "close-windshield-motion-v1"})
        loaded = load_file(str(file))
        q = score(groups["test"], loaded, cutoff)
        for a, b in groups["test"].values():
            np.testing.assert_array_equal(
                departure_probability(a, model), departure_probability(a, loaded)
            )
        report.update(
            passed=q["distinctGroups"] >= 3 and q["bad"] == 0,
            independent=q,
            reg=reg,
            cutoff=cutoff,
            verifiedAfterReload=sum(len(b) for a, b in groups["test"].values()),
        )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["passed"], report.get("independent"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
