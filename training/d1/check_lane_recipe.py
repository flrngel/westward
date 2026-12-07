"""Check the staged Torch model and optimizer on CPU without launching Halo or a cloud job."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.numpy import load_file


def check(root, data, output):
    code = root / "halo/competition/westward"
    sys.path.insert(0, str(code.resolve()))
    from train import Adapter, MenuOptimizer, WEIGHTS, features, load_adapter, predict, records, sha

    config = yaml.safe_load((code / "recipe.yaml").read_text())
    result = json.loads((root / "results.json").read_text())
    chosen = root / result["selected"]
    bundle = root / "halo"
    hashes = json.loads((bundle / "files.json").read_text())
    if any(sha(bundle / file) != digest for file, digest in hashes.items()):
        raise ValueError("Reproduction files changed")
    train = bundle / "features/train"
    x, y = list(features(train)), records(train / "targets.jsonl")
    if config["per_device_train_batch_size"] != len(x) or len({v[-1] for v in x}) != len(x):
        raise ValueError("Incorrect full-batch size or repeated training inputs")
    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    model = Adapter(x, y)
    opt = MenuOptimizer(model)
    n = model.config.num_labels
    labels = torch.tensor([v["target"] + [0.] * (n - len(v["target"])) for v in y], dtype=torch.float64)
    for step in range(1, config["max_steps"] + 1):
        opt.zero_grad()
        order = torch.randperm(len(x))
        losses = model(input_ids=order[:, None], labels=labels[order])
        opt.losses = losses.detach()
        losses.sum().backward()
        opt.step()
        if all(s.done for s in opt.solvers):
            break
    else:
        raise ValueError("The staged step budget cannot fit this model")
    output.mkdir(parents=True)
    model.export(output)
    a, b = (load_file(p / WEIGHTS) for p in (chosen, output))
    if a.keys() != b.keys():
        raise ValueError("Changed output layers")
    errors = {k: float(np.max(abs(a[k] - b[k]))) for k in a}
    local, portable = map(load_adapter, (chosen, output))
    metrics = {}
    for split in ("train", "validation", "test"):
        differences = []
        for row in features(data / "features" / split):
            p, q = (predict(h, *row[:4]) for h in (local, portable))
            if p.argmax() != q.argmax():
                raise ValueError(f"Different choice on {split}")
            differences.append(float(np.max(abs(p-q))))
        metrics[split] = dict(sameChoices=len(differences), maxProbabilityError=max(differences))
    if not all(v["maxProbabilityError"] < 1e-4 for v in metrics.values()):
        raise ValueError("Local and portable readouts differ")
    report = dict(runtime="CPU Torch model and optimizer only", torch=str(torch.__version__),
                  trainableParameters=sum(p.numel() for p in model.parameters()), steps=step,
                  maxTensorError=max(errors.values()), splits=metrics, filesSHA256=sha(bundle / "files.json"))
    (output / "parity.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "data", "output"):
        parser.add_argument(key, type=Path)
    check(**vars(parser.parse_args()))
