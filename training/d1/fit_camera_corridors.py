"""Train, reload and independently grade a camera-only temporal occupancy predictor."""

import argparse, gc, json, os
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx import nn, optimizers as optim
from demonstration_seeds import splits
from drivers.local_vision.corridor_motion import CorridorMotion, HORIZONS
from drivers.local_vision.memory_pressure import (
    require_headroom,
    footprint,
    FOOTPRINT_LIMIT,
)
from teacher_queue_returns import sha


def bound():
    require_headroom()
    if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
        raise MemoryError("Corridor training exceeded the native memory budget")


class Dataset:
    def __init__(self, root, seeds):
        self.records = []
        self.positions = []
        for seed in seeds:
            dest = root / str(seed)
            card = json.loads((dest / "receipt.json").read_text())
            if (
                seed == 61583
                or seed != card["seed"]
                or sha(dest / "labels.npz") != card["labels"]
                or sha(dest / "pictures.npy") != card["pixels"]
            ):
                raise ValueError("Different physical occupancy archive")
            images = np.load(dest / "pictures.npy", mmap_mode="r", allow_pickle=False)
            with np.load(dest / "labels.npz", allow_pickle=False) as d:
                pack = {k: d[k] for k in d.files}
            limits = pack["windows"]
            if (
                len(images) != len(pack["frames"])
                or any(pack["frames"][limits] - pack["frames"][limits - 4] != 48)
                or np.any(pack["truth"][limits] < 0)
            ):
                raise ValueError("Discontinuous camera time")
            mark = len(self.records)
            self.records.append((seed, images, pack))
            self.positions.extend((mark, k) for k in limits)

    def batch(self, indices, rng=None):
        vx = []
        wx = []
        yy = []
        ref = []
        keys = []
        for j in indices:
            which, k = self.positions[j]
            seed, im, p = self.records[which]
            rr = np.array([k - 4, k - 2, k])
            # Page only this batch of pictures. No whole-dataset float image allocation.
            vx.append(im[rr])
            s = p["sensors"][rr]
            b = p["baseline"][k]
            wx.append(
                [
                    *(s[:2, :3] / [20, 20, 15]).reshape(-1),
                    *(s[2] / [20, 20, 15, 5]),
                    b[0] / 36,
                    b[1] / 12,
                    b[3],
                ]
            )
            yy.append(p["truth"][k])
            ref.append([*b, s[2, 0]])
            keys.append((seed, int(p["frames"][k])))
        video = np.array(vx, dtype="f4") / 127.5 - 1.0
        if rng is not None:
            video *= rng.uniform(0.95, 1.05, (len(vx), 1, 1, 1, 1)).astype("f4")
        return (
            mx.array(video),
            mx.array(np.array(wx, dtype="f4")),
            np.array(yy),
            np.array(ref),
            keys,
        )


def predictions(net, d):
    results = []
    targets = []
    base = []
    events = []
    for i in range(0, len(d.positions), 24):
        bound()
        x, g, y, r, key = d.batch(range(i, min(i + 24, len(d.positions))))
        results.append(np.asarray(mx.clip(net(x, g), 0, 1)) * 36)
        targets.append(y)
        base.append(r)
        events += key
    return (
        np.concatenate(results),
        np.concatenate(targets),
        np.concatenate(base),
        events,
    )


def metrics(z, y, base, keys):
    med = z[:, :, :, 1]
    lower = z[:, :, :, 0]
    true = y[:, :, :, 0]
    near = true[:, :, 1] < 24
    raw = base[:, 0, None]
    wheel = base[:, 4, None]
    closing = base[:, 1, None]
    cv = np.minimum(
        36, raw + np.maximum(0, wheel - closing) * np.array(HORIZONS)[None, :]
    )
    ec = np.abs(med[:, :, 1] - true[:, :, 1])
    err = lambda a, mask: float(np.mean(a[mask]))
    f = near[:, 1:]
    unsafe = 0
    gain = 0
    useful = set()
    # The detached safety screen is deliberately restricted to the actual standing queue.
    envelope = (
        (base[:, 2] > 0)
        & (base[:, 0] > 2.95)
        & (base[:, 0] < 4.7)
        & (base[:, 4] < 1.3)
        & (base[:, 3] > 0)
    )
    cert = (
        envelope
        & (lower[:, 0, 1] >= 2.95)
        & (lower[:, 1, 1] > 0.5 + raw[:, 0])
        & (lower[:, 2, 1] > 1.0 + raw[:, 0])
    )
    truth = (
        (true[:, 0, 1] >= 2.75)
        & (true[:, 1, 1] >= raw[:, 0] + 0.35)
        & (true[:, 2, 1] >= raw[:, 0] + 0.7)
        & (y[:, 1:, 1, 1].min(1) > 6)
    )
    unsafe = int((cert & ~truth).sum())
    gain = int((cert & truth).sum())
    useful = {(s, f // 600) for (s, f), flag in zip(keys, cert & truth) if flag}
    return dict(
        rows=len(y),
        occupiedFuture=int(f.sum()),
        medianMAE=err(ec[:, 1:], f),
        persistenceMAE=err(np.abs(raw - true[:, :, 1])[:, 1:], f),
        velocityMAE=err(np.abs(cv - true[:, :, 1])[:, 1:], f),
        currentMAE=err(ec[:, 0], near[:, 0]),
        currentBaseline=err(np.abs(raw[:, 0] - true[:, 0, 1]), near[:, 0]),
        adjacentMAE=err(
            np.abs(med[:, :, [0, 2]] - true[:, :, [0, 2]]), true[:, :, [0, 2]] < 24
        ),
        lowerBoundCoverage=float(np.mean(true >= lower)),
        standingQueue=int(envelope.sum()),
        newOpenings=gain,
        unsafeOpenings=unsafe,
        distinctOpeningGroups=len(useful),
    )


def run(root, out, epochs):
    out.mkdir(exist_ok=True, parents=True)
    d = {k: Dataset(root, ss) for k, ss in splits(True).items()}
    mx.set_memory_limit(2 * 1024**3)
    mx.set_cache_limit(128 * 1024**2)
    mx.random.seed(308019)
    rng = np.random.default_rng(308019)
    model = CorridorMotion()
    mx.eval(model.parameters())
    optimizer = optim.AdamW(learning_rate=0.0009, weight_decay=0.0002)
    tau = mx.array([0.05, 0.5, 0.9])

    def loss(m, x, g, y):
        z = m(x, g)
        er = y[:, :, :, None] - z
        weights = (1 + 1.35 * (y < 0.65)) * mx.array([0.8, 1.8, 0.8])[None, None, :]
        return mx.mean(weights[:, :, :, None] * mx.maximum(tau * er, (tau - 1) * er))

    fn = nn.value_and_grad(model, loss)
    best = None
    log = []
    for ep in range(epochs):
        if ep == 7:
            optimizer.learning_rate = 0.00035
        perm = rng.permutation(len(d["train"].positions))
        losses = []
        model.train()
        for start in range(0, len(perm), 24):
            if start % 384 == 0:
                bound()
            x, g, y, _, _ = d["train"].batch(perm[start : start + 24], rng)
            lossval, grad = fn(model, x, g, mx.array(y[:, :, :, 0] / 36))
            optimizer.update(model, grad)
            mx.eval(model.parameters(), optimizer.state, lossval)
            losses.append(lossval.item())
        model.eval()
        pr = predictions(model, d["validation"])
        m = metrics(*pr)
        score = (
            m["medianMAE"]
            + 0.25 * m["currentMAE"]
            + 0.18 * m["adjacentMAE"]
            + m["unsafeOpenings"]
        )
        log.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), **m))
        print(json.dumps(log[-1]), flush=True)
        if best is None or score < best[0]:
            best = score, ep + 1
            model.save_weights(str(out / "camera-corridors.safetensors"))
        del pr
        gc.collect()
        mx.clear_cache()
    net = CorridorMotion()
    net.load_weights(str(out / "camera-corridors.safetensors"))
    net.eval()
    mx.eval(net.parameters())
    m = metrics(*predictions(net, d["test"]))
    good = (
        m["medianMAE"] < 0.90 * m["persistenceMAE"]
        and m["medianMAE"] < m["velocityMAE"]
    )
    rep = dict(
        epochs=log,
        selectedEpoch=best[1],
        test=m,
        passedPerception=good,
        passedDrivingCandidate=good
        and not m["unsafeOpenings"]
        and m["distinctOpeningGroups"] >= 3,
        verifiedAfterReload=m["rows"],
        trainRows=len(d["train"].positions),
        inputs="Three preceding RGB exposures and onboard camera and wheel measurements",
    )
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "epochs"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=12)
    run(**vars(p.parse_args()))
