"""Select additional camera histories from physical transitions across the complete teacher drive."""

import hashlib, json
from collections import defaultdict
from demonstrated_lanes import spans, coverage


def schedule(tape, n):
    base, _ = coverage(tape, n, focused=True)
    with tape.open() as f:
        bus = [
            q["bus"][-1] | {"indicator": q["command"].get("indicator", "off")}
            for k, l in enumerate(f)
            if k < n and (q := json.loads(l))
        ]
    if len(bus) != n:
        raise ValueError("Incomplete vehicle tape")
    speed = [b["wheelSpeedMps"] for b in bus]
    events = defaultdict(list)

    def ends(key, flags, min_ticks, after=False):
        for a, b in spans(flags, min_ticks):
            t = b if after else (a + b) // 2
            if t < n:
                events[key].append(t)

    ends("queue departure", [v < 0.5 for v in speed], 7, True)
    ends(
        "brake release",
        [b["brake"] > 0.12 and v < 14 for b, v in zip(bus, speed)],
        4,
        True,
    )
    ends(
        "rolling acceleration",
        [
            0.7 < v < 9 and b["longitudinalAccelMps2"] > 0.7 and b["indicator"] == "off"
            for b, v in zip(bus, speed)
        ],
        4,
    )
    ends(
        "rolling deceleration",
        [2 < v < 17 and b["longitudinalAccelMps2"] < -0.8 for b, v in zip(bus, speed)],
        4,
    )
    ends(
        "bend",
        [
            v >= 4 and 2 < abs(b["yawRateDegS"]) < 14 and b["indicator"] == "off"
            for b, v in zip(bus, speed)
        ],
        5,
    )
    ends("after indicator", [b["indicator"] in ("left", "right") for b in bus], 5, True)
    ends(
        "steady motion",
        [
            v > 4 and abs(b["longitudinalAccelMps2"]) < 0.35 and b["indicator"] == "off"
            for b, v in zip(bus, speed)
        ],
        15,
    )
    mask = bytearray(n)
    tags = []
    for block in range(8):
        lo, hi = block * n // 8, (block + 1) * n // 8
        for kind, times in events.items():
            # Favor events of this kind without a prior camera history, then spread
            # the examples across the block. All inputs here come from the bus.
            pool = [t for t in times if lo <= t < hi and t >= 25 and t + 18 < n]
            if not pool:
                continue

            def score(t):
                a, b = max(0, t - 24), min(n, t + 20)
                return (sum(mask[a:b]), sum(base[a:b]), abs(t - (lo + hi) // 2), t)

            t = min(pool, key=score)
            a, b = t - 30, t + 22
            mask[max(0, a) : min(n, b)] = bytes([1]) * len(mask[max(0, a) : min(n, b)])
            tags.append([t, kind])
    return mask, dict(
        events=sorted(tags),
        photos=sum(mask),
        tickMaskSHA256=hashlib.sha256(mask).hexdigest(),
    )
