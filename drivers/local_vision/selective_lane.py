"""Change a D1 lane preference only when independently fitted heads agree on a measured advantage."""

import numpy as np

from .lane_decisions import actions, risks_and_values, vector


def members(tensors):
    count = len(tensors["memberWeights"])
    for i in range(count):
        yield {
            **{k: tensors[k] for k in ("flowConfig", "flowNodes") if k in tensors},
            **{
                k: tensors["member" + k.title()][i]
                for k in ("center", "basis", "spread", "mean", "scale")
            },
            "weights": tensors["memberWeights"][i],
        }


def validate(t):
    count, width, outputs = t["memberWeights"].shape
    mean = t["memberMean"]
    center, basis, spread = (t["member" + k] for k in ("Center", "Basis", "Spread"))
    if (
        count < 2
        or outputs != 3
        or mean.shape != (count, width - 1)
        or t["memberScale"].shape != mean.shape
        or np.min(t["memberScale"]) <= 0
        or center.ndim != 2
        or center.shape[0] != count
        or spread.shape[0] != count
        or basis.shape != (*center.shape, spread.shape[1])
        or np.min(spread) <= 0
        or t["limits"].shape != (2,)
        or not (0 <= t["limits"][0] <= 1)
        or t["limits"][1] <= 0
        or any(not np.isfinite(v).all() for v in t.values())
    ):
        raise ValueError("Malformed selective lane weights")


def predict(names, h, state, prior, tensors):
    through, shifts = actions(names, state)
    old = names[int(np.argmax(prior))]
    if not through or not shifts or old not in (*through, *shifts):
        return prior
    best_through = max(through, key=lambda v: prior[names.index(v)])
    best = None
    max_risk, min_gain = tensors["limits"]
    for side in shifts:
        if old not in through and old != side:
            continue
        choose_shift = old in through
        offered = side if choose_shift else best_through
        lower = np.inf
        for model in members(tensors):
            x = vector(side, state, h, prior, names, model)
            # Columns represent failed shift, signed shift-minus-keep metres,
            # and failed keep. The receiving option must be certified.
            w = model["weights"]
            pair = dict(model, weights=w[:, [0 if choose_shift else 2, 1]])
            risk, delta = risks_and_values(x, pair)
            gain = delta if choose_shift else -delta
            if risk > max_risk or gain < min_gain:
                break
            lower = min(lower, gain)
        else:
            if best is None or lower > best[0]:
                best = (lower, offered)
    if best is None:
        return prior
    first, second = names.index(old), names.index(best[1])
    out = np.asarray(prior, "f8").copy()
    out[first], out[second] = out[second], out[first]
    return out
