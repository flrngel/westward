"""Export a local motion forest and verify it against every registered held-out camera state."""

import argparse, json
from pathlib import Path
import joblib
import numpy as np
from safetensors.numpy import save_file
from drivers.local_vision.learned_preview import (
    reference,
    features,
    PreviewForest,
    FILE,
)
from demonstration_seeds import splits


def export(source, corpus, out):
    m = joblib.load(source)
    trees = [e.tree_ for e in m.estimators_]
    shape = (len(trees), max(t.node_count for t in trees))
    feature = np.full(shape, -2, "i4")
    cut = np.zeros(shape, "f8")
    children = np.full(shape + (2,), -1, "i4")
    value = np.zeros(shape + (4,), "f8")
    for i, t in enumerate(trees):
        n = t.node_count
        feature[i, :n] = t.feature
        cut[i, :n] = t.threshold
        children[i, :n, 0] = t.children_left
        children[i, :n, 1] = t.children_right
        value[i, :n] = t.value[:, :, 0]
    out.mkdir(parents=True, exist_ok=True)
    save_file(
        dict(feature=feature, cut=cut, children=children, value=value), str(out / FILE)
    )
    real = PreviewForest(out / FILE)
    report = {}
    for phase, seeds in splits(True).items():
        n = 0
        for seed in seeds:
            for l in (corpus / f"camera-{seed}" / "envelope.jsonl").open():
                r = json.loads(l)
                p = reference(r["options"])
                x = features(r["state"], p) if p else None
                if x is None:
                    continue
                np.testing.assert_allclose(
                    m.predict([x])[0], real.predict(x), atol=1e-8, rtol=0
                )
                n += 1
        report[phase] = n
    (out / "preview-reload.json").write_text(json.dumps(report))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "corpus", "out"):
        a.add_argument(k, type=Path)
    export(**vars(a.parse_args()))
