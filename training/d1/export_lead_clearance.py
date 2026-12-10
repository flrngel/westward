"""Export the independent following calibration and verify all reloaded tree predictions."""

import argparse, json, shutil
from pathlib import Path
import joblib
import numpy as np
from safetensors.numpy import save_file
from fit_lead_clearance import input_matrix
from drivers.local_vision.visible_lead_forecast import FILE, LeadClearance


def run(src, fit, base, out):
    info = json.loads((fit / "report.json").read_text())
    if not (
        info["passed"]
        and info["trainSeeds"] == [8421, 11003, 152003, 152009]
        and info["validationSeed"] == 17389
        and info["testSeed"] == 29443
    ):
        raise ValueError("Missing independent physical gate")
    cut, extra = info["selected"]
    models = joblib.load(fit / "local-fit.joblib")
    tensors = {"settings": np.array([cut, extra], dtype="f8")}
    for name, m in zip(("confidence", "speed", "depth"), models, strict=True):
        rows = [p[0].nodes for p in m._predictors]
        shape = (len(rows), max(map(len, rows)))
        feature = np.full(shape, -1, dtype="i4")
        threshold = np.zeros(shape)
        children = np.zeros((*shape, 2), dtype="i4")
        value = np.zeros(shape)
        for i, r in enumerate(rows):
            for j, n in enumerate(r):
                if n["is_leaf"]:
                    value[i, j] = n["value"]
                else:
                    feature[i, j] = n["feature_idx"]
                    threshold[i, j] = n["num_threshold"]
                    children[i, j] = n["left"], n["right"]
        for k, v in dict(
            feature=feature,
            cut=threshold,
            child=children,
            value=value,
            bias=m._baseline_prediction.ravel().astype("f8"),
        ).items():
            tensors[f"{name}.{k}"] = v
    out.mkdir(exist_ok=True, parents=True)
    for p in base.glob("*.safetensors"):
        shutil.copy2(p, out / p.name)
    f = out / FILE
    save_file(
        tensors,
        str(f),
        metadata={
            "source": "onboard camera and independent physical clearance calibration"
        },
    )
    loaded = LeadClearance(f)
    stats = {}
    for seed in (*info["trainSeeds"], 17389, 29443):
        d = np.load(src / f"{seed}.npy")
        x = input_matrix(d)
        for i, m in enumerate(models):
            exact = m.decision_function(x) if i == 0 else m.predict(x)
            got = np.array([loaded.raw(loaded.models[i], q) for q in x])
            np.testing.assert_allclose(got, exact, atol=1e-8, rtol=1e-8)
        changes = sum(loaded.forecast(v) is not None for v in d[:, 7:])
        stats[seed] = [len(d), changes]
        if seed == 29443 and changes != info["independent"]["changed"]:
            raise ValueError("Deployment scope differs")
    (out / "following-reload.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("src", "fit", "base", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
