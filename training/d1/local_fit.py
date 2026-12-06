"""Post-train D1's existing final RMSNorm on the Mac with a frozen visual and language backbone."""

import argparse
import hashlib
import json
import math
import shutil
import struct
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx_vlm import load
from mlx_vlm.models.d1_lfm3_vl.prompt import readout_table
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.drive import MODEL, REVISION
from drivers.local_vision.memory_pressure import require_headroom

WEIGHT = "language_model.model.embedding_norm.weight"


def rows(data, split):
    return [json.loads(line) for line in (data / split / "rows.jsonl").read_text().splitlines()]


def infer(model, root, row):
    with Image.open(root / row["image"]) as im:
        image = im.convert("RGB")
    if hashlib.sha256(image.tobytes()).hexdigest() != row["pixels"]:
        raise ValueError(f"Wrong observation for frame {row['frame']}")
    (head,) = row["query"]
    return model.system_one(row["state"], row["query"], media=[image])["answers"][head]


@contextmanager
def capture(engine):
    original = engine._read
    observation = {}

    def record(group, ends, hidden, positions):
        (q,) = group
        ((slot,),) = ends
        observation["hidden"] = np.array(hidden[slot])
        return original(group, ends, hidden, positions)

    engine._read = record
    try:
        yield observation
    finally:
        del engine._read


def features(model, directory, samples):
    # Cache only the backbone's frozen native activations. The cache key binds
    # ordered image hashes, structured prompts, labels and upstream weights.
    ident = hashlib.sha256((directory / "rows.jsonl").read_bytes()).hexdigest()
    cache = directory.parent.parent / f"d1-hidden-{REVISION[:12]}-{ident[:16]}.npy"
    if cache.exists():
        hidden = np.load(cache, allow_pickle=False)
    else:
        hidden = []
        with capture(model.engine) as captured:
            for i, row in enumerate(samples):
                if i % 50 == 0:
                    require_headroom()
                answer = infer(model, directory, row)
                if answer["choice"] != row["teacher"]:
                    raise ValueError(f"Archived teacher mismatch at {row['frame']}")
                hidden.append(captured["hidden"])
                if i % 200 == 0:
                    print(directory.name, i, "/", len(samples), flush=True)
        hidden = np.stack(hidden)
        with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as f:
            np.save(f, hidden, allow_pickle=False)
            name = f.name
        Path(name).replace(cache)
    output, embeddings = [], {}
    engine = model.engine
    embed = model.language_model.model.embed_tokens
    for row, vector in zip(samples, hidden, strict=True):
        (q,) = engine.named(row["query"]).values()
        tokens, forms, _ = readout_table(engine.tokenizer, q)
        if tokens not in embeddings:
            embeddings[tokens] = np.array(embed(mx.array(tokens))).astype(np.float32)
        names = list(q.criteria)
        target = row.get("targetDistribution", row["teacherDistribution"])
        mix = row.get("teacherMix", 0.0 if row["source"] == "binding_constraint" else 0.65)
        output.append(
            (
                vector.astype(np.float32),
                embeddings[tokens],
                forms,
                engine.calibration.temperature(q) if engine.calibration else 1.0,
                names.index(row["label"]),
                np.array([target[n] for n in names], dtype=np.float32),
                1.0 if "targetDistribution" in row else mix,
                next(iter(row["query"])),
                row["teacher"] != row["label"],
                row["label"],
                row.get("sampleWeight"),
            )
        )
    return output


def loss_gradient(example, gain, *, native_scores=None):
    h, embeddings, forms, temperature, target, teacher, anchor, _, _, _, weight = example
    values = (embeddings @ (h * gain))[forms] if native_scores is None else native_scores
    winners = forms[np.arange(len(forms)), np.argmax(values, axis=1)]
    logits = values.max(axis=1) / temperature
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    # A mixed target preserves ambiguity among physically feasible maneuvers.
    error = probs - anchor * teacher
    error[target] -= 1 - anchor
    return (
        -math.log(max(probs[target], 1e-12)),
        int(probs.argmax() == target),
        (error @ embeddings[winners]) * h / temperature * (weight if weight is not None else 1.0),
    )


def metrics(samples, gain):
    terms = [loss_gradient(x, gain)[:2] for x in samples]
    correct = np.asarray([v[1] for v in terms])
    losses = np.asarray([v[0] for v in terms])
    maneuver = np.asarray([x[7] == "maneuver" for x in samples])
    review = np.asarray([x[7] == "priority" and x[6] == 0 for x in samples])
    labels = np.asarray([x[9] for x in samples])
    per_action = [correct[maneuver & (labels == label)].mean() for label in sorted(set(labels[maneuver]))]
    return dict(
        rows=len(terms),
        nll=float(losses.mean()),
        maneuverAgreement=float(correct[maneuver].mean()),
        maneuverMacroAccuracy=float(np.mean(per_action)),
        explanationAccuracy=float(correct[review].mean()) if review.any() else None,
        explanationNLL=float(losses[review].mean()) if review.any() else None,
    )


def maneuver_margin_basis(train):
    # Preserve directions that separate nearly tied feasible trajectories.
    margins = []
    for h, embed, forms, temp, _, _, _, head, corrected, _, _ in train:
        if head != "maneuver" or corrected:
            continue
        scores = (embed @ h)[forms]
        top, runner = np.argsort(scores.max(axis=1))[-2:][::-1]
        distance = (scores[top].max() - scores[runner].max()) / temp
        if distance < 1.5:
            tokens = forms[np.arange(len(forms)), scores.argmax(axis=1)]
            direction = h * (embed[tokens[top]] - embed[tokens[runner]])
            if np.linalg.norm(direction) > 1e-9:
                margins.append((distance, direction / np.linalg.norm(direction)))
    if not margins:
        return None
    closest = sorted(margins, key=lambda x: x[0])[:384]
    return np.linalg.qr(np.stack([d for _, d in closest], axis=1), mode="reduced")[0]


def validation_key(metrics):
    if metrics["explanationAccuracy"] is None:
        return metrics["maneuverMacroAccuracy"], -metrics["nll"]
    return metrics["explanationAccuracy"], -(metrics["nll"] + metrics["explanationNLL"])


def update(train, validation, width):
    gain = np.ones(width, dtype=np.float32)
    first, second = np.zeros_like(gain), np.zeros_like(gain)
    rng = np.random.default_rng(8421)
    initial = metrics(validation, gain)
    best = gain.copy()
    best_key = validation_key(initial)
    basis = maneuver_margin_basis(train)
    selected = None
    history, step = [], 0
    for epoch in range(4):
        corrections = [i for i, x in enumerate(train) if x[8] and x[10] is None]
        order = rng.permutation(list(range(len(train))) + 4 * corrections)
        for start in range(0, len(train), 16):
            grad = np.mean([loss_gradient(train[i], gain)[2] for i in order[start : start + 16]], axis=0)
            step += 1
            first = 0.9 * first + 0.1 * grad
            second = 0.999 * second + 0.001 * grad**2
            gain -= 0.002 * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
            np.clip(gain, 0.85, 1.15, out=gain)
        delta = gain - 1
        directions = {"raw": delta}
        if basis is not None:
            directions["constrained"] = delta - basis @ (basis.T @ delta)
        for name, direction in directions.items():
            for scale in (0.0625, 0.125, 0.25, 0.5, 1.0):
                candidate = np.clip(1 + scale * direction, 0.85, 1.15)
                m = metrics(validation, candidate)
                key = validation_key(m)
                item = dict(epoch=epoch + 1, direction=name, scale=scale, **m)
                history.append(item)
                if m["maneuverAgreement"] >= initial["maneuverAgreement"] - 0.01 and key > best_key:
                    best, best_key, selected = candidate.copy(), key, item
    return best, dict(
        optimizerSteps=step,
        validationBase=initial,
        validationCandidates=history,
        selected=selected,
        selectedValidationObjective=-best_key[1],
    )


def export(source, out, new):
    # The published MLX checkpoint is a single shard. Copy it and replace only
    # the existing FP16 normalization vector, preserving every packed 4-bit tensor.
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        dest = Path(scratch) / "model"
        shutil.copytree(source, dest, ignore=shutil.ignore_patterns(".*"))
        weights = dest / "model.safetensors"
        # HF cache blobs can be read-only. Only grant write access to the private copy.
        weights.chmod(weights.stat().st_mode | 0o200)
        with weights.open("r+b") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            entry = json.loads(stream.read(length))[WEIGHT]
            begin, end = entry["data_offsets"]
            if entry["dtype"] != "F16" or entry["shape"] != list(new.shape) or end - begin != new.size * 2:
                raise ValueError("Unexpected RMSNorm checkpoint layout")
            stream.seek(8 + length + begin)
            stream.write(new.astype("<f2").tobytes())
        if out.exists():
            raise FileExistsError(out)
        dest.rename(out)


def score(model, root, samples):
    hits, loss, by_head = 0, 0.0, {}
    reviewed = [0, 0]
    for i, row in enumerate(samples):
        if i % 50 == 0:
            require_headroom()
        (head,) = row["query"]
        a = infer(model, root, row)
        ok = int(a["choice"] == row["label"])
        total = by_head.setdefault(head, [0, 0])
        total[0] += ok
        total[1] += 1
        if row["source"] == "binding_constraint":
            reviewed[0] += ok
            reviewed[1] += 1
        hits += ok
        loss -= math.log(max(1e-12, a["probabilities"][row["label"]]))
    return dict(
        rows=len(samples), agree=hits, nll=loss / len(samples), byHead=by_head, reviewedExplanations=reviewed
    )


def run(data, output):
    require_headroom()
    mx.set_memory_limit(4 * 1024**3)
    mx.set_cache_limit(96 * 1024**2)
    root = Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            local_files_only=True,
            allow_patterns=["*.safetensors", "*.json", "*.jinja"],
        )
    )
    model = load(str(root))[0]
    output.mkdir(parents=True, exist_ok=False)
    train = features(model, data / "train", rows(data, "train"))
    valid = features(model, data / "validation", rows(data, "validation"))
    norm = model.language_model.model.embedding_norm
    original = np.array(norm.weight).astype(np.float32)
    gain, result = update(train, valid, len(original))
    new = original * gain
    (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    if not np.any(new.astype(np.float16) != original.astype(np.float16)):
        raise RuntimeError("No validation-selected update")
    result.update(
        base=MODEL,
        revision=REVISION,
        parameter=WEIGHT,
        trainable=len(new),
        maxWeightChange=float(np.max(np.abs(new - original))),
    )
    export(root, output / "mlx4", new)
    # Seal candidate before scores from held-out geography can be read.
    (output / "selection.json").write_text(json.dumps(result, indent=2) + "\n")
    test = rows(data, "test")
    result["testBase"] = score(model, data / "test", test)
    norm.weight = mx.array(new).astype(norm.weight.dtype)
    example = rows(data, "validation")[0]
    before = infer(model, data / "validation", example)
    del model, norm, train, valid
    import gc

    gc.collect()
    mx.clear_cache()
    model = load(str(output / "mlx4"))[0]
    after = infer(model, data / "validation", example)
    if before != after:
        raise ValueError("Reload changed the native decision probabilities")
    result["reloadExact"] = True
    result["testTuned"] = score(model, data / "test", test)
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.data, a.out)
