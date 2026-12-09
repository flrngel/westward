from pathlib import Path
import json, math, numpy as np
from decision_dataset import rows
from drivers.local_vision.path_range import features


def truth(f, map_, station, origin_station=None):
    j, x, z, _ = map_.T
    idx = np.searchsorted(j, station)
    loc = map_[max(0, idx - 34) : idx + 90]

    def project(xx, zz):
        xx, zz = np.asarray(xx)[:, None], np.asarray(zz)[:, None]
        a = loc[:-1, 1:3]
        delta = np.diff(loc[:, 1:3], axis=0)
        l2 = np.maximum(0.00001, np.sum(delta * delta, axis=1))
        dx = xx - a[:, 0]
        dz = zz - a[:, 1]
        u = np.clip((dx * delta[:, 0] + dz * delta[:, 1]) / l2, 0, 1)
        vx = dx - u * delta[:, 0]
        vz = dz - u * delta[:, 1]
        best = np.argmin(vx * vx + vz * vz, axis=1)
        h = np.arange(len(best))
        h0 = np.arctan2(delta[best, 0], delta[best, 1])
        off = (vz[h, best] * delta[best, 0] - vx[h, best] * delta[best, 1]) / np.sqrt(
            l2[best]
        )
        s = loc[best, 0] + u[h, best] * np.diff(loc[:, 0])[best]
        return s, off, h0

    ex, ez, hd = f["observerPose"]
    a = [
        q
        for q in f["actors"]
        if abs(q["dy"]) < 3.5 and -6 < q["center"][1] < 68 and abs(q["center"][0]) < 24
    ]
    arr = np.array([[0, 0]] + [q["center"] for q in a])
    rx, rz = arr.T
    c, s = math.cos(hd), math.sin(hd)
    sta, lateral, yaw = project(ex - c * rx + s * rz, ez + s * rx + c * rz)
    offset = lateral[0]
    if abs(offset) > 1.1 or abs(math.sin(yaw[0] - hd)) > 0.17:
        return
    g = 65.0
    person = 65.0
    v = 0.0
    for ai, q in enumerate(a, 1):
        theta = math.radians(q["axisDeg"]) + yaw[ai] - hd
        w = (
            abs(math.cos(theta)) * q["widthM"] / 2
            + abs(math.sin(theta)) * q["lengthM"] / 2
        )
        long = (
            abs(math.sin(theta)) * q["widthM"] / 2
            + abs(math.cos(theta)) * q["lengthM"] / 2
        )
        # Include the actual ego deviation as well as the centre of the through lane.
        if abs(lateral[ai] - 0.5 * offset) > w + 1.12 + 0.5 * abs(offset):
            continue
        dist = sta[ai] - sta[0]
        if dist + long < 0:
            continue
        gap = max(0, dist - long - 2.33)
        if q["kind"] in ("bike", "pedestrian"):
            person = min(person, gap)
        if gap < g:
            g = gap
            v = max(0, q["speed"] * math.cos(theta))
    return g, v, person, sta[0]


def build(seed, d, ref, maps, o):
    X = []
    Y = []
    M = []
    for i, seg in enumerate(
        json.load(open(d / str(seed) / "sections.json"))["segments"]
    ):
        fmap = maps / f"{seed}-{i}.json"
        f = ref / f"{seed}-{i}.jsonl"
        if not f.exists():
            f = f.with_suffix(".verified-prefix.jsonl")
        if not (fmap.exists() and f.exists()):
            raise FileNotFoundError(fmap)
        geom = np.array(json.load(open(fmap)))
        q = {p["frame"]: p for p in rows(f)}
        ep = d / seg["directory"]
        for row in rows(ep / "drive.jsonl"):
            t = row["observationFrame"]
            s = row["roadScene"]
            ob = row["observation"]
            n = ob["routeEstimate"]
            if (
                t % 24
                or t + 48 not in q
                or abs(s.get("laneOffsetFromItineraryM", 0)) > 0.4
                or s["occludedSides"]
                or s["crosswalk"]
                or s["stopPositionM"] is not None
                or s["rule"]
                or (s["junction"] and abs(s["junction"]["distanceM"]) < 18)
            ):
                continue
            v = features(
                s["lane"],
                ob["vision"],
                s["actors"],
                ob["vehicle"],
                s["map"]["cameraSurfaceBands"],
            )
            if v is None:
                continue
            label = truth(q[t], geom, n["stationM"])
            future = truth(q[t + 48], geom, n["stationM"] + 0.8 * v[0])
            if label is None or future is None:
                continue
            g, lead, person, st = label
            gg, lf, pp, plus = future
            X.append(v)
            Y.append([g, lead, person, gg + plus - st, lf, pp + plus - st])
            M.append([i, t, n["stationM"], n["curveSpeedMph"] * 0.44704])
    np.savez_compressed(o / f"path-{seed}.npz", x=X, y=Y, meta=M)
    print(seed, len(X), flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Build curved-lane range features and detached physical targets."
    )
    for arg in ("corpus", "traffic", "maps", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for seed in (8421, 17389, 29443):
        build(seed, a.corpus, a.traffic, a.maps, a.out)
