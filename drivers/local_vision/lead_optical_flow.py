"""Measure the apparent expansion of features on a photographed lead vehicle."""

import cv2
import numpy as np


def scale_rate(old, new, old_box, new_box, dt):
    """Forward/backward KLT tracks in both silhouettes, rejecting ambiguous texture."""
    if not 0.15 <= dt <= 1.3:
        return
    a = np.array(old_box) * 2
    b = np.array(new_box) * 2
    if min(*a[2:], *b[2:]) < 12 or np.max(
        abs((a[:2] + a[2:] / 2) - (b[:2] + b[2:] / 2))
    ) > max(30, 0.65 * max(b[2:])):
        return
    if max(a[2:] / b[2:]) > 2 or min(a[2:] / b[2:]) < 0.5:
        return
    lo = np.maximum(0, np.floor(np.minimum(a[:2], b[:2]) - 16).astype(int))
    hi = np.minimum(
        [old.shape[1], old.shape[0]],
        np.ceil(np.maximum(a[:2] + a[2:], b[:2] + b[2:]) + 16).astype(int),
    )
    if np.any(hi - lo < 10):
        return
    imgs = [np.ascontiguousarray(f[lo[1] : hi[1], lo[0] : hi[0]]) for f in (old, new)]
    a[:2] -= lo
    b[:2] -= lo
    mask = np.zeros_like(imgs[0])
    x, y = np.maximum(0, np.ceil(a[:2] + 0.1 * a[2:]).astype(int))
    xx, yy = np.floor(a[:2] + 0.90 * a[2:]).astype(int)
    mask[y:yy, x:xx] = 255
    p = cv2.goodFeaturesToTrack(
        imgs[0],
        maxCorners=45,
        qualityLevel=0.015,
        minDistance=2.5,
        mask=mask,
        blockSize=3,
    )
    if p is None or len(p) < 5:
        return
    kw = dict(
        winSize=(11, 11),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 18, 0.015),
    )
    q, v, err = cv2.calcOpticalFlowPyrLK(imgs[0], imgs[1], p, None, **kw)
    if q is None:
        return
    pp, w, _ = cv2.calcOpticalFlowPyrLK(imgs[1], imgs[0], q, None, **kw)
    if pp is None:
        return
    mask = (
        (v.ravel() > 0)
        & (w.ravel() > 0)
        & (np.linalg.norm(pp[:, 0] - p[:, 0], axis=1) < 0.75)
        & (err.ravel() < 22)
    )
    mask &= np.all(q[:, 0] >= b[:2] + 0.04 * b[2:], axis=1) & np.all(
        q[:, 0] <= b[:2] + 0.96 * b[2:], axis=1
    )
    p, q = p[mask, 0], q[mask, 0]
    if len(p) < 5:
        return
    i, j = np.triu_indices(len(p), 1)
    ds = np.linalg.norm(p[i] - p[j], axis=1)
    good = ds > max(5, 0.20 * min(a[2:]))
    if good.sum() < 6:
        return
    ratios = np.linalg.norm(q[i] - q[j], axis=1)[good] / ds[good]
    scale = np.median(ratios)
    spread = np.median(abs(ratios - scale))
    if scale < 0.7 or scale > 1.45 or spread > 0.085:
        return
    return np.array(
        [
            (scale - 1) / dt,
            spread / dt,
            len(p),
            np.ptp(p[:, 0]) / max(1, a[2]),
            np.ptp(p[:, 1]) / max(1, a[3]),
            np.median(q[:, 0] - p[:, 0]) / dt,
            np.median(q[:, 1] - p[:, 1]) / dt,
            (np.sqrt(np.prod(b[2:] / a[2:])) - 1) / dt,
        ],
        dtype="f4",
    )


def scene_features(history):
    """Frames are (time, gray windshield, visual lead box, vehicle bus, reconstructed gap)."""
    now, image, box, bus, vision = history[-1]
    gap = vision["frontGapM"]
    closing = vision["closingMps"]
    current = vision.get("mainLead") or {}
    if (
        box is None
        or gap is None
        or closing is None
        or not 1.6 < gap < 65
        or abs(bus["yawRateDegS"]) > 6
        or bus["gear"] != "D"
        or abs(current.get("gapM", 999) - gap) > max(4, 0.20 * gap)
    ):
        return
    pairs = []
    for i in (1, 3, 5):
        if len(history) <= i:
            continue
        t, old, bb, old_bus, old_v = history[-1 - i]
        if (
            old is None
            or bb is None
            or (old_v.get("mainLead") or {}).get("kind") != current.get("kind")
        ):
            continue
        flow = scale_rate(old, image, bb, box, now - t)
        if flow is None:
            continue
        dist = gap + 1.67
        vel = 0.5 * (bus["wheelSpeedMps"] + old_bus["wheelSpeedMps"]) - dist * flow[0]
        pairs.append((now - t, vel, flow))
    if not pairs:
        return
    speeds = [v for _, v, _ in pairs]
    i = min(
        range(len(pairs)), key=lambda k: pairs[k][2][1] + 0.02 / max(0.2, pairs[k][0])
    )
    dt, ved, fl = pairs[i]
    return np.asarray(
        [
            gap,
            closing,
            bus["wheelSpeedMps"],
            bus["wheelSpeedMps"] - closing,
            bus["longitudinalAccelMps2"],
            abs(bus["rackDeg"]),
            abs(bus["yawRateDegS"]),
            bus["pitchDeg"],
            current.get("confidence", 0.0),
            box[2],
            box[3],
            len(pairs),
            dt,
            ved,
            np.median(speeds),
            np.ptp(speeds),
            *fl,
        ],
        dtype="f4",
    )
