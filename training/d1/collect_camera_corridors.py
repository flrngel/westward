"""Dense multi-view video with future physical traffic labels in the fixed current ego frame."""

import argparse, base64, gzip, hashlib, io, json, math
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from camera_plan_archive import reuse_complete
from collect_recorded_maneuvers import equal_bus
from demonstration_seeds import SEEDS
from queue_departure_examples import STEP
from teacher_queue_returns import sha


def clip(points, k, t, sign):
    if not points:
        return []
    out = []
    for a, b in zip(points, points[1:] + points[:1]):
        ina = sign * (a[k] - t) >= 0
        inb = sign * (b[k] - t) >= 0
        if ina:
            out.append(a)
        if ina != inb:
            u = (t - a[k]) / (b[k] - a[k])
            out.append((a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])))
    return out


def distances(origin, snapshot):
    x0, z0, theta = origin
    sn, cs = math.sin(theta), math.cos(theta)
    out = np.full(3, 36.0)
    vru = np.full(3, 36.0)
    for ident, kind, x, z, h, w, l in snapshot["actors"]:
        dx, dz = x - x0, z - z0
        rx, rz = sn * dz - cs * dx, sn * dx + cs * dz
        if not (-8 < rz < 50 and abs(rx) < 18):
            continue
        u = h - theta
        s, c = math.sin(u), math.cos(u)
        # Body length vector points along (-sin(relative yaw),cos(relative yaw)).
        corners = [
            (rx + X * c - Z * s, rz + X * s + Z * c)
            for X, Z in (
                (-0.5 * w, -0.5 * l),
                (0.5 * w, -0.5 * l),
                (0.5 * w, 0.5 * l),
                (-0.5 * w, 0.5 * l),
            )
        ]
        for i, m in enumerate((-3.2, 0.0, 3.2)):
            shape = clip(clip(corners, 0, m - 1.08, 1), 0, m + 1.08, -1)
            if not shape or max(p[1] for p in shape) < 2.33:
                continue
            gap = max(0, min(p[1] for p in shape) - 2.33)
            out[i] = min(out[i], gap)
            if kind in ("pedestrian", "bike", "bicycle", "motorcycle"):
                vru[i] = min(vru[i], gap)
    return out, vru


def collect(cams, src, out, seed, url, verify_each=False):
    if seed not in SEEDS or not reuse_complete(src, cams, seed, None, True):
        raise ValueError("Independent complete camera drive required")
    tape = src / f"{seed}-source.jsonl"
    with tape.open() as f:
        rows = [
            (r["frame"], r["command"], r["odo"], r["bus"])
            for l in f
            if (r := json.loads(l))
        ]
    dest = out / str(seed)
    dest.mkdir(exist_ok=True, parents=True)
    photos = {}
    sensor = []
    baseline = []
    previous = None
    anchors = set()
    with gzip.open(cams / str(seed) / "camera-choices.jsonl.gz", "rt") as file:
        for l in file:
            q = json.loads(l)
            fr = q["frame"]
            o = q["observation"]
            v = o["vehicle"]
            vi = o["vision"]
            s = q["state"]
            if fr != rows[fr // 12][0] or fr in photos:
                raise ValueError("Changed or duplicate camera tick")
            photos[fr] = (q["image"], q["pixels"])
            if fr % 600 == 0 or previous is None or fr - previous != 12:
                anchors.add(fr)
            previous = fr
            sensor.append(
                [
                    v["wheelSpeedMps"],
                    v["yawRateDegS"],
                    v["pitchDeg"],
                    v["longitudinalAccelMps2"],
                ]
            )
            baseline.append(
                [
                    min(36, vi["frontGapM"]) if vi["frontGapM"] is not None else 36,
                    (
                        vi["closingMps"]
                        if vi["closingMps"] is not None
                        else v["wheelSpeedMps"]
                    ),
                    int(list(s["feasiblePaths"]) == ["yield"]),
                    int(vi["rangeObserved"]),
                ]
            )
    frames = list(photos)
    wanted = {f + h for f in frames if f + 96 < rows[-1][0] for h in (0, 48, 96)}
    if verify_each:
        anchors = set(frames)
    different = set()
    poses = {}
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = b.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/depth-motion",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/depth-motion")
            pg.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station:0});}""",
                seed,
            )
            for start in range(0, len(rows) - 1, 60):
                batch = [
                    [fr, c, rows[k + 1][2], fr in photos, fr in anchors, fr in wanted]
                    for k in range(start, min(start + 60, len(rows) - 1))
                    for fr, c, _, _ in [rows[k]]
                ]
                for (fr, *_), (pose, buf, bus) in zip(
                    batch, pg.evaluate(STEP, batch), strict=True
                ):
                    if pose:
                        poses[fr] = pose
                    if buf:
                        name, digest = photos[fr]
                        with (
                            Image.open(cams / str(seed) / name) as im,
                            Image.open(io.BytesIO(base64.b64decode(buf))) as mosaic,
                        ):
                            if (
                                not equal_bus(rows[fr // 12][3], bus)
                                or hashlib.sha256(
                                    im.convert("RGB").tobytes()
                                ).hexdigest()
                                != digest
                            ):
                                raise ValueError(
                                    f"Changed physical bus or archived D1 image at {seed}/{fr}"
                                )
                            actual = mosaic.convert("RGB").resize(
                                (624, 264), Image.Resampling.BILINEAR
                            )
                            recorded = im.crop((0, 48, 624, 312)).convert("RGB")
                            if actual.tobytes() != recorded.tobytes():
                                if not verify_each:
                                    raise ValueError(
                                        f"Changed rendered exposure at {seed}/{fr}; re-evaluate every image"
                                    )
                                different.add(fr)
        finally:
            b.close()
    if set(poses) != wanted:
        raise ValueError("Incomplete detached targets")
    pictures = np.lib.format.open_memmap(
        dest / "pictures.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(frames), 108, 256, 3),
    )
    y = np.full((len(frames), 3, 3, 2), -1.0, dtype="f4")
    windows = []
    # A non-identical view invalidates its entire continuous sequence. All remaining
    # RGB frames in verify-each mode have been matched byte for byte, including history.
    excluded = set()
    if different:
        for group in np.split(
            np.asarray(frames), np.flatnonzero(np.diff(frames) != 12) + 1
        ):
            if any(int(f) in different for f in group):
                excluded.update(map(int, group))
    for i, fr in enumerate(frames):
        name, digest = photos[fr]
        with Image.open(cams / str(seed) / name) as im:
            im = im.convert("RGB")
            if hashlib.sha256(im.tobytes()).hexdigest() != digest:
                raise ValueError("Different D1 exposure")
            # The RGB cameras occupy the left inset. The reconstruction and text are excluded.
            pictures[i] = np.asarray(
                im.crop((0, 48, 624, 312)).resize((256, 108), Image.Resampling.BILINEAR)
            )
        if fr in excluded or fr + 96 >= rows[-1][0]:
            continue
        for j, ofs in enumerate((0, 48, 96)):
            y[i, j] = np.stack(
                distances(poses[fr]["observer"], poses[fr + ofs]), axis=1
            )
        if i >= 4 and fr - frames[i - 4] == 48:
            windows.append(i)
    pictures.flush()
    del pictures
    np.savez_compressed(
        dest / "labels.npz",
        frames=frames,
        windows=windows,
        sensors=np.asarray(sensor, "f4"),
        baseline=np.asarray(baseline, "f4"),
        truth=y,
    )
    rep = dict(
        seed=seed,
        exposures=len(frames),
        realWindows=len(windows),
        verifiedWheelAndRGB=len(anchors) - len(different),
        mismatchedRGB=sorted(different),
        excludedFromContinuousSequences=len(excluded),
        verifiedEveryExposure=verify_each,
        horizons=[0, 0.8, 1.6],
        tape=sha(tape),
        labels=sha(dest / "labels.npz"),
        pixels=sha(dest / "pictures.npy"),
        sensorInputs="three RGB camera mosaics and onboard instruments",
    )
    (dest / "receipt.json").write_text(json.dumps(rep, indent=2))
    print(seed, len(frames), len(windows), len(anchors), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for n in ("cams", "src", "out"):
        ap.add_argument(n, type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--verify-each", action="store_true")
    collect(**vars(ap.parse_args()))
