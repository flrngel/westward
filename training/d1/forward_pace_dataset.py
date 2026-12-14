from pathlib import Path
from collections import deque
import json, numpy as np, math
from decision_dataset import rows, traffic


def cars(frame, origin):
    x0, z0, h = origin
    x, z, hd = frame["observerPose"]
    c = math.cos(h)
    s = math.sin(h)
    cc = math.cos(h - hd)
    ss = math.sin(h - hd)
    for a in frame["actors"]:
        if abs(a["dy"]) > 3.2:
            continue
        xx, zz = a["center"]
        ax = (z - z0) * s - (x - x0) * c + xx * cc + zz * ss
        az = (x - x0) * s + (z - z0) * c - xx * ss + zz * cc
        if not -12 < az < 123:
            continue
        i = math.radians(a["axisDeg"]) + (h - hd)
        si, co = abs(math.sin(i)), abs(math.cos(i))
        w, l = a["widthM"] * 0.5, a["lengthM"] * 0.5
        yield (
            ax,
            az,
            si * l + co * w,
            co * l + si * w,
            max(0, a["speed"] * math.cos(i)),
            a["kind"],
        )


from drivers.local_vision.forward_pace import update
from drivers.local_vision.cruise import following_target

BONUS = np.array([0.0, 0.65, 1.5, 3.0, 5.0])


def label(frames, lane, v, nom, cap):
    origin = frames[0]["observerPose"]
    targets = np.minimum(cap, nom + BONUS)
    sp = np.full(len(targets), v)
    st = np.zeros(len(targets))
    safe = np.full(len(sp), np.inf)
    headroom = safe.copy()
    human = safe.copy()
    lx, lz = np.array([[p[0], p[1]] for p in lane]).T
    slope = np.clip((lx[-1] - lx[-2]) / max(0.1, lz[-1] - lz[-2]), -0.5, 0.5)
    for f in frames:
        occ = list(cars(f, origin))
        if occ:
            X, Z, w, l, pace = np.array([r[:5] for r in occ]).T
            center = np.interp(Z, lz, lx) + np.maximum(0, Z - lz[-1]) * slope
            valid = (abs(X - center) <= 1.12 + w)[:, None] & (
                Z[:, None] + l[:, None] >= st[None, :] - 0.65
            )
            margin = Z[:, None] - l[:, None] - 2.33 - st[None, :]
            cl = np.where(valid, margin, 150.0)
            reserve = (
                2.7
                + 0.55 * sp[None, :]
                + np.maximum(0, sp[None, :] ** 2 / 7.6 - pace[:, None] ** 2 / 12)
            )
            safe = np.minimum(
                safe, np.where(valid, margin - reserve, np.inf).min(axis=0)
            )
            head = 2.7 + 1.05 * np.minimum(sp[None, :], pace[:, None])
            headroom = np.minimum(
                headroom, np.where(valid, margin - head, np.inf).min(axis=0)
            )
            person = np.array([q[-1] in ("pedestrian", "bike") for q in occ])
            human = np.minimum(
                human, np.where(valid & person[:, None], cl, np.inf).min(axis=0)
            )
        nv = np.maximum(
            0,
            sp
            + 0.2
            * np.clip(
                np.where((targets > sp) & (targets >= 5), 2.4, 1.2) * (targets - sp),
                -4.3,
                3.55,
            ),
        )
        st += 0.1 * (sp + nv)
        sp = nv
    return np.stack(
        (np.clip(safe, -30, 80), np.clip(headroom, -30, 80), np.clip(human, 0, 80), st)
    )


def collect(root, references, out, seed):
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"{seed}.npz"
    if path.exists():
        return
    X = []
    Y = []
    meta = []
    history = deque(maxlen=5)
    for c, sec in enumerate(
        json.load(open(root / str(seed) / "sections.json"))["segments"]
    ):
        p = root / sec["directory"]
        f = references / f"{seed}-{c}.jsonl"
        if not f.exists():
            f = f.with_suffix(".verified-prefix.jsonl")
        refs = {r["frame"]: r for r in rows(f)}
        history.clear()
        for r, truth in zip(
            rows(p / "drive.jsonl"),
            rows(p / "episodes/evaluator-traffic.jsonl"),
            strict=True,
        ):
            obs = r["observation"]
            s = r["roadScene"]
            v = obs["vision"]
            b = obs["vehicle"]
            nav = obs["routeEstimate"]
            t = r["observationFrame"]
            assert t == truth["frame"]
            g = v["frontGapM"]
            ego = max(0.0, b["wheelSpeedMps"])
            cap = nav["curveSpeedMph"] * 0.44704
            lv = max(0.0, ego - v["closingMps"]) if v["closingMps"] is not None else 0
            base = following_target(cap, ego, lv, g) if g is not None else cap
            x = update(history, t / 60, v, b, s["actors"], cap, base)
            if x is None or t % 24 or t + 120 not in refs:
                continue
            if (
                s["occludedSides"]
                or s["signal"]["associated"]
                or s["stopPositionM"] is not None
                or s["crosswalk"]
                or abs(s.get("laneOffsetFromItineraryM", 0)) > 0.4
                or s["rule"]
                or s["junction"]
                and abs(s["junction"]["distanceM"]) < 23
            ):
                continue
            lane = s["lane"]
            if len(lane) < 3 or lane[-1][1] < 24:
                continue
            y = label([refs[t + i] for i in range(0, 121, 12)], lane, ego, base, cap)
            tt = traffic(truth)
            X.append(x)
            Y.append(y)
            meta.append(
                [
                    c,
                    t,
                    nav["stationM"],
                    tt.phase in ("amber", "red") and tt.line < 60,
                    tt.person,
                ]
            )
    np.savez_compressed(path, x=X, y=Y, meta=meta)
    print(seed, len(Y), flush=True)


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "references", "output"):
        a.add_argument(k, type=Path)
    z = a.parse_args()
    for seed in (8421, 17389, 29443):
        collect(z.root, z.references, z.output, seed)
