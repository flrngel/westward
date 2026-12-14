"""Camera and wheel-history representation for a short, moving follow candidate."""


def update(history, now, vision, bus, actors, cap, base):
    g = vision["frontGapM"]
    v = bus["wheelSpeedMps"]
    c = vision["closingMps"]
    if history and (now <= history[-1][0] or now - history[-1][0] > 0.33):
        history.clear()
    main, wide = vision["mainLead"], vision["wideLead"]
    sources = vision["rangeSources"]

    def lens(o):
        if not o:
            return [75.0, 0.0, 0.0, 0.0]
        return [
            min(o["gapM"], 75.0),
            float(o.get("trackId") is not None),
            float(bool(o.get("clippedSide"))),
            float(o.get("kind") in ("pedestrian", "bicycle", "motorcycle")),
        ]

    leads = [
        a
        for a in actors
        if a["kind"] in ("car", "truck", "bus")
        and a["ageS"] <= 0.42
        and a["relation"] == "ahead in lane"
        and 0 < a["at"][1] < 55
    ]
    leads.sort(key=lambda a: a["footprint"]["center"][1])
    a = leads[0] if leads else {}
    f = a.get("footprint", {})
    pace = (a["forecast"][0][1] - a["at"][1]) if a.get("forecast") else -1
    rear = bool(vision.get("rearBrakeFaces") or vision.get("trackedRearPanel"))
    others = [d for key, d in sources.items() if key not in ("frontMain", "frontWide")]
    reading = [
        now,
        v,
        75.0 if g is None else g,
        max(0, v - (c if c is not None else v)),
        pace,
        lens(main)[0],
        lens(wide)[0],
    ]
    history.append(reading)
    if (
        len(history) < 5
        or g is None
        or not 2.9 < g < 50
        or v < 0.4
        or v > 18
        or cap - base < 0.35
        or abs(bus["yawRateDegS"]) > 9
        or rear
        or min(others, default=100) < g + 1
    ):
        return
    if any(
        o
        and o["gapM"] < g + 1
        and (o.get("clippedSide") or o["kind"] not in ("car", "truck", "bus"))
        for o in (main, wide)
    ):
        return
    if any(
        a["kind"] not in ("car", "truck", "bus")
        and abs(a["at"][0]) < 7
        and -7 < a["at"][1] < 42
        for a in actors
    ):
        return
    X = [
        v,
        g,
        reading[3],
        cap,
        base,
        g - 0.55 * v - v**2 / 7.6 + reading[3] ** 2 / 12,
        pacedef(pace),
        len(leads),
        *lens(main),
        *lens(wide),
        *f.get("center", (12.0, 58.0)),
        f.get("lengthM", 0),
        f.get("widthM", 0),
        float(f.get("cameraCount", 0)),
        f.get("boxIoU", 0),
        f.get("worstViewIoU", 0),
        float(a.get("stationaryObservedS", 0)),
        float(vision["rangeObserved"]),
        len(sources),
        bus["yawRateDegS"],
        bus["pitchDeg"],
        bus["longitudinalAccelMps2"],
        float(
            vision.get("provisionalRange") is not None
            and bool(vision.get("provisionalRange"))
        ),
    ]
    d = 0
    prev = reading
    for i, k in enumerate(list(history)[:-1][::-1]):
        dt = prev[0] - k[0]
        d += dt * (prev[1] + k[1]) / 2
        gap = now - k[0]
        if i in (0, 2, 3):
            X.extend(
                [min(35, max(-15, (d + reading[j] - k[j]) / gap)) for j in (2, 5, 6)]
            )
            X.extend(k[3:5])
        prev = k
    return X


def pacedef(v):
    return min(30, max(-8, v))


_MODEL = None


def candidate(x):
    """Return a checked speed alternative in a steadily observed travel lane."""
    if x is None:
        return None
    global _MODEL
    if _MODEL is None:
        import json
        from pathlib import Path

        _MODEL = json.loads(Path(__file__).with_name("forward-pace.json").read_text())
    from .oncoming import estimate

    cap, nominal = x[3:5]
    chosen = None
    for bonus in (0.65, 1.5, 3.0, 5.0):
        extra = min(bonus, cap - nominal)
        if extra < 0.45:
            break
        bound = estimate(_MODEL["model"], [*x, extra])
        if bound >= _MODEL["threshold"]:
            chosen = {
                "targetMps": nominal + extra,
                "predictedReserveM": round(bound, 2),
            }
        if extra >= cap - nominal:
            break
    return chosen
