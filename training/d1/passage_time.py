"""Measure elapsed time to the same road positions in two actual driving continuations."""

import itertools

import numpy as np


def elapsed_saving(arms, action):
    hold, move = arms["yield"], arms[action]
    count = hold["ticks"]
    if (
        count < 10
        or move["ticks"] != count
        or any(any(a["incidents"]) or not a["consistentRoute"] for a in (hold, move))
    ):
        return None
    series = []
    origins = []
    for arm in (hold, move):
        trace = arm["trace"]
        if len(trace) != count or any(
            b["frame"] - a["frame"] != 12 for a, b in itertools.pairwise(trace)
        ):
            raise ValueError("The fork does not contain consecutive 5 Hz exposures")
        origin = trace[-1]["remainingM"] + arm["routeMeters"]
        origins.append(origin)
        series.append(np.r_[0.0, [origin - s["remainingM"] for s in trace]])
    if (
        abs(origins[0] - origins[1]) > 1e-5
        or hold["trace"][0]["frame"] != move["trace"][0]["frame"]
    ):
        raise ValueError("Different origins for paired passage times")
    a, b = series
    far = max(a[-1], b[-1])
    if far < 2 or (
        abs(a[-1] - b[-1]) < 1 and max(abs(a[-1] - a[-10]), abs(b[-1] - b[-10])) < 0.3
    ):
        # Neither arm made useful progress, or both ended at the same queue.
        return {"seconds": 0.0, "crossings": 0, "censored": 0, "sameStop": True}

    def crossing(s, marker):
        found = np.flatnonzero(s >= marker)
        if not len(found):
            return count / 5, False
        i = int(found[0])
        r = (marker - s[i - 1]) / (s[i] - s[i - 1])
        return (i - 1 + r) / 5, True

    gains = []
    censored = 0
    for z in np.linspace(0.45 * far, 0.90 * far, 7):
        ta, fa = crossing(a, z)
        tb, fb = crossing(b, z)
        if not (fa or fb):
            raise ValueError("No branch reached a requested marker")
        censored += int(not (fa and fb))
        gains.append(ta - tb)
    return {
        "seconds": float(np.median(gains)),
        "crossings": len(gains),
        "censored": censored,
        "sameStop": False,
    }


def attach(corpus, labels, split_rows):
    import json
    from pathlib import Path

    for split, rr in split_rows.items():
        with (labels / (split + ".jsonl")).open() as source:
            for line, row in zip(source, rr, strict=True):
                a = json.loads(line)["input"]
                names, _, _, _, target, where = row
                if (
                    tuple(a["menu"]) != tuple(names)
                    or where != (a["seed"], a["section"], a["frame"])
                    or a["seed"] == 61583
                ):
                    raise ValueError(
                        "Passage time belongs to a different camera decision"
                    )
                path = Path(a["image"])
                folder = corpus / path.parent
                arms = json.loads((folder / "trials.json").read_text())
                packet = json.loads((folder / "choice.json").read_text())
                if (
                    packet["pixels"] != a["pixels"]
                    or set(names) != set(arms)
                    or len(names) != 2
                    or "yield" not in names
                ):
                    raise ValueError("Camera or measured arms differ")
                raw = elapsed_saving(arms, next(n for n in names if n != "yield"))
                if raw is not None:
                    target["passageGainS"] = raw["seconds"]


def conservative_rank(metrics, normal):
    base = normal(metrics)
    if base is None:
        return
    clocks = [z["passageSeconds"] for k, z in metrics.items() if k.startswith("loop")]
    if not clocks or min(clocks) < -0.1 or sum(clocks) < 0.45:
        return
    return (sum(clocks), *base)
