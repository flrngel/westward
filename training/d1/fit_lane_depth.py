import json
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

from drivers.local_vision.depth_network import DepthNetwork
from drivers.local_vision.lane_depth import DEPTH
from drivers.local_vision.memory_pressure import require_headroom

mx.set_memory_limit(1 << 30)
mx.set_cache_limit(48 << 20)
B = 96


class Corpus:
    def __init__(self, root, id):
        self.file = sorted(root.glob(f"{id}-*-rgb.npy"))
        self.p = [np.load(f, mmap_mode="r") for f in self.file]
        if not self.p:
            raise ValueError("No camera samples")
        self.y = np.concatenate(
            [np.load(f.with_name(f.name.replace("-rgb", "-labels"))) for f in self.file]
        )
        self.ends = np.cumsum([len(z) for z in self.p])
        self.geo = self.y[:, :6].astype("f4") / np.array([12, 3.2, 8, 8, 8, 8], "f4")
        self.bins = np.searchsorted(DEPTH, self.y[:, 6], side="left").astype("i4")

    def batch(self, ids, rng=None):
        grp = np.searchsorted(self.ends, ids, side="right")
        start = np.r_[0, self.ends[:-1]]
        x = np.empty((len(ids), 9, 10, 20, 9), dtype=np.uint8)
        for g in np.unique(grp):
            sel = grp == g
            x[sel] = self.p[g][ids[sel] - start[g]]
        x = mx.array(x).astype(mx.float32) / 127.5 - 1
        g = mx.array(self.geo[ids])
        if rng is not None:
            x = x * rng.uniform(0.86, 1.13) + rng.uniform(-0.08, 0.08)
        return x, g, mx.array(self.bins[ids])


def predict(model, c):
    out = []
    for i in range(0, len(c.y), B):
        x, g, _ = c.batch(np.arange(i, min(len(c.y), i + B)))
        out.append(np.array(mx.softmax(model(x, g), axis=-1)))
    return np.concatenate(out, axis=0)


def summary(c, p):
    curve = np.cumsum(p, axis=-1)[:, :-1]
    occupied = c.y[:, 6, None] <= DEPTH
    true = occupied.ravel()
    score = curve.ravel()
    pos = float(np.mean(-np.log(np.maximum(score[true], 1e-7))))
    neg = float(np.mean(-np.log(np.maximum(1 - score[~true], 1e-7))))
    return {
        "rows": len(c.y),
        "ordinalBalancedLoss": (pos + neg) / 2,
        "meanAbsErrorM": float(
            np.mean(np.abs(np.r_[DEPTH, 34][np.argmax(p, axis=1)] - c.y[:, 6]))
        ),
        "unsafeClose": int(sum((curve[:, 3] < 0.035) & (c.y[:, 6] < 7))),
        "vulnerableFalseClear": int(sum((curve[:, 5] < 0.035) & (c.y[:, 7] < 11))),
        "freeAt15": int(sum(curve[:, 5] < 0.035)),
    }


def run(root, out):
    out.mkdir(exist_ok=True)
    train = Corpus(root, 8421)
    val = Corpus(root, 17389)
    rng = np.random.default_rng(8107)
    mx.random.seed(8107)
    model = DepthNetwork()
    opt = optim.AdamW(learning_rate=0.0012, weight_decay=0.001)
    mx.eval(model.parameters())

    def loss(model, x, g, b):
        raw = model(x, g)
        ce = nn.losses.cross_entropy(raw, b, reduction="mean")
        score = mx.clip(
            mx.cumsum(mx.softmax(raw, axis=-1), axis=-1)[:, :9], 1e-6, 1 - 1e-6
        )
        pos = mx.arange(9)[None, :] >= b[:, None]
        return 0.55 * ce + mx.mean(
            mx.where(pos, -1.5 * mx.log(score), -mx.log(1 - score))
        )

    value = nn.value_and_grad(model, loss)
    saved = None
    hist = []
    base = summary(
        val,
        np.broadcast_to(
            np.bincount(train.bins, minlength=10) / len(train.bins), (len(val.y), 10)
        ),
    )
    print("reference", base, flush=True)
    for epoch in range(18):
        perm = rng.permutation(len(train.y))
        losses = []
        if epoch == 8:
            opt.learning_rate = 0.0005
        if epoch == 13:
            opt.learning_rate = 0.00023
        for i in range(0, len(perm), B):
            if i % (B * 32) == 0:
                require_headroom()
            x, g, b = train.batch(perm[i : i + B], rng)
            l, grads = value(model, x, g, b)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, l)
            losses.append(l.item())
        y = summary(val, predict(model, val))
        y["epoch"] = epoch + 1
        y["trainLoss"] = float(np.mean(losses))
        hist.append(y)
        print(y, flush=True)
        if (
            saved is None
            or y["ordinalBalancedLoss"] < saved["ordinalBalancedLoss"] - 0.001
        ):
            saved = y.copy()
            model.save_weights(str(out / "lane-depth.safetensors"))
        if epoch + 1 - saved["epoch"] >= 5:
            break
    model.load_weights(str(out / "lane-depth.safetensors"))
    test = Corpus(root, 29443)
    p = predict(model, test)
    test_report = summary(test, p)
    # An engineer can review exact conservative clearances and calibration without using these predictions to control the scored commute.
    for name, c in [("validation", val), ("test", test)]:
        pv = predict(model, c) if name == "validation" else p
        np.save(out / (name + "-probabilities.npy"), pv)
    report = {
        "trainingSeed": 8421,
        "selectionSeed": 17389,
        "unseenSeed": 29443,
        "trainingRows": len(train.y),
        "prior": base,
        "history": hist,
        "selected": saved,
        "test": test_report,
    }
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print("held-out", test_report, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.data, args.output)
