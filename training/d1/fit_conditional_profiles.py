"""Retain joint leaf outcomes and measure the range of attainable teacher trajectories."""

import argparse, json, shutil
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file, save_file
from drivers.local_vision.learned_preview import FILE, PreviewForest, rollout
from fit_learned_preview import data
from teacher_queue_returns import sha


def fit(corpus, parent, out):
    d = data(corpus)
    root = PreviewForest(parent / FILE)
    tr = d["train"]
    x = np.stack([q[0] for q in tr])
    y = np.stack([q[1] for q in tr])
    leaves = np.stack([root.leaf_nodes(q) for q in x])
    ids = np.array([q[-1][0] for q in tr])
    if len(set(ids)) != 4 or 61583 in ids:
        raise ValueError("Missing or leaked training commutes")
    # An independent support window is identified within its source, never by a global simulator coordinate.
    windows = np.array([int(q[-1][0]) * 1000000 + int(q[-1][1]) // 180 for q in tr])
    a = load_file(parent / FILE)
    a.update(
        observedProfileLeaves=leaves.astype("i4"),
        observedProfileTargets=y,
        observedProfileSeeds=ids.astype("i4"),
        observedProfileWindows=windows,
    )
    out.mkdir(parents=True, exist_ok=True)
    for f in parent.glob("*.safetensors"):
        if f.name != FILE:
            shutil.copyfile(f, out / f.name)
    save_file({k: np.ascontiguousarray(v) for k, v in a.items()}, out / FILE)
    model = PreviewForest(out / FILE)
    rep = dict(
        parent=sha(parent / FILE),
        trainingExamples=len(tr),
        trainingSeeds=sorted(map(int, set(ids))),
    )
    for k in ("validation", "test"):
        measures = []
        for xx, yy, v, rack, limit, p, r, z, old, loc in d[k]:
            m = root.predict(xx)
            np.testing.assert_allclose(model.predict(xx), m, rtol=0, atol=0)
            modes = model.profiles.candidates(model.leaf_nodes(xx), m)
            curves = [
                rollout(
                    p["path"],
                    np.clip(t[3], -0.56, 0.56),
                    v,
                    np.clip(v + t[:3], 0, limit),
                    rack,
                    limit,
                )
                for t in [m, *(val for val, _, _ in modes)]
            ]
            es = [np.linalg.norm(c[:, :2] - z[:, :2], axis=1).mean() for c in curves]
            measures.append(
                (len(modes), es[0], min(es), min(old, es[0]) - min(old, *es))
            )
        a = np.array(measures)
        rep[k] = dict(
            n=len(a),
            withAlternative=int(sum(a[:, 0] > 0)),
            meanADE=float(a[:, 1].mean()),
            closestModeADE=float(a[:, 2].mean()),
            addedCloserByHalfMetre=int(sum(a[:, 3] > 0.5)),
        )
    (out / "forecast-coverage.json").write_text(json.dumps(rep, indent=2))
    print(rep, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "parent", "out"):
        p.add_argument(k, type=Path)
    fit(**vars(p.parse_args()))
