"""Local transverse image motion and a magnified RGB crop from the decision mosaic."""

import json
import math

import cv2
import numpy as np

CONTRACT = "mounted-front-motion-v1"
MARKER = "westward-input.json"
DESCRIPTION = (
    "The lower right tile of the current-camera mosaic magnifies a forward-road region. "
    "frontMotion contains camera bearings and apparent lateral motion after local background compensation. "
    "Upright features have ground-plane range and short-history lateral velocity estimates. "
    "Features can be traffic, scenery, lighting, or camera motion. Inspect the RGB views. "
    "Bearings and angular velocities are positive to the right.\n"
)


def _upright_features(front, history, bus):
    gray = cv2.cvtColor(front, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    focal = w / (2 * math.tan(math.radians(25)))
    horizon = h / 2 - focal * math.tan(math.radians(1.5))
    local_bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((1, 13), np.uint8))
    contrast = cv2.subtract(local_bg, gray)
    mask = np.uint8(contrast >= 14) * 255
    mask[: int(horizon + 2)] = 0
    mask[int(h * 0.82) :] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 1), np.uint8))
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    prior = (
        cv2.resize(history, (w, h), interpolation=cv2.INTER_LINEAR)
        if np.max(history) > 12
        else None
    )
    if prior is not None:
        prior = cv2.cvtColor(prior, cv2.COLOR_BGR2GRAY)
    travel = bus["wheelSpeedMps"] * 0.4
    yaw = math.radians(bus["yawRateDegS"]) * 0.4
    found = []
    for i in range(1, n):
        x, y, bw, bh, area = map(int, stats[i])
        depth = 1.36 * focal / max(1, y + bh - horizon)
        right = (x + bw / 2 - w / 2) * depth / focal
        if not (
            3 < depth < 50
            and abs(right) < 9
            and 0.5 < bh * depth / focal < 2.5
            and 0.075 < bw * depth / focal < 1.25
            and 1.35 <= bh / bw <= 8
            and area / (bw * bh) > 0.2
        ):
            continue
        mean = float(
            contrast[y : y + bh, x : x + bw][ids[y : y + bh, x : x + bw] == i].mean()
        )
        lateral_v = None
        if prior is not None:
            px = x + bw / 2
            prev_z = max(2.0, depth * math.cos(yaw) - right * math.sin(yaw) + travel)
            expect_x = (
                w / 2 + focal * (right * math.cos(yaw) + depth * math.sin(yaw)) / prev_z
            )
            expect_foot = horizon + 1.36 * focal / prev_z
            # A small image context helps distinguish a body from a painted stripe.
            pad = 3
            xa, xb = max(0, x - pad), min(w, x + bw + pad)
            ya, yb = max(0, y - pad), min(h, y + bh + pad)
            scale = float(np.clip(depth / prev_z, 0.65, 1.5))
            sw, sh = max(3, round((xb - xa) * scale)), max(4, round((yb - ya) * scale))
            template = cv2.resize(
                gray[ya:yb, xa:xb], (sw, sh), interpolation=cv2.INTER_AREA
            )
            expected_left = expect_x - (px - xa) * scale
            expected_top = expect_foot - (y + bh - ya) * scale
            rx = round(min(28, max(8, 0.4 * 3.5 * focal / prev_z)))
            sx, sy = max(0, round(expected_left) - rx), max(0, round(expected_top) - 6)
            search = prior[
                sy : min(h, round(expected_top) + sh + 7),
                sx : min(w, round(expected_left) + sw + rx + 1),
            ]
            if (
                min(template.shape)
                and search.shape[0] >= sh
                and search.shape[1] >= sw
                and template.std() > 8
            ):
                scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
                _, peak, _, (mx, my) = cv2.minMaxLoc(scores)
                if peak >= 0.58 and 0 < mx < scores.shape[1] - 1:
                    lateral_v = round(
                        float((expected_left - sx - mx) * prev_z / focal / 0.4), 1
                    )
        toward = (
            lateral_v is not None and right * lateral_v < 0 and abs(lateral_v) > 0.35
        )
        rank = min(80, mean) * (1.5 if toward else 1) / ((1 + abs(right) / 7) * (depth + 5))
        found.append(
            (
                rank,
                (x + bw / 2, y + bh / 2),
                {
                    "lateralM": round(right, 1),
                    "depthM": round(depth, 1),
                    "lateralMps": lateral_v,
                },
            )
        )
    return sorted(found, key=lambda item: -item[0])[:3]


def model_input(media, prompt):
    header, payload = prompt.rsplit("\n", 1)
    state = json.loads(payload)
    if "frontMotion" in state:
        raise ValueError("D1 front motion was already computed")
    mosaic = cv2.imdecode(np.frombuffer(media, np.uint8), cv2.IMREAD_COLOR)
    if mosaic is None or mosaic.shape != (540, 864, 3):
        raise ValueError(
            "Expected the eight-camera D1 mosaic and two front history tiles"
        )
    front = mosaic[:243, :432]
    gray = cv2.cvtColor(
        cv2.resize(front, (311, 175), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    # The strip is generated from front-main pixel samples at fixed ages by
    # NavigationObservation. Missing history is a black tile.
    history = mosaic[365:, 492:803]
    older = mosaic[365:, 60:371]
    patches = []
    if np.max(history) > 12:
        previous = cv2.cvtColor(history, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            gray, previous, None, 0.5, 3, 13, 3, 5, 1.2, 0
        )

        # Local background motion absorbs turns and forward expansion. Use a
        # second window for persistence only when an older view is available.
        def residual(field):
            scaled = np.clip(np.rint(4 * field + 128), 0, 255).astype(np.uint8)
            return (
                scaled.astype(np.float32)
                - cv2.medianBlur(scaled, 31).astype(np.float32)
            ) / 4

        dx = residual(-flow[:, :, 0])
        amplitude = np.abs(dx)
        has_older = np.max(older) > 12
        if has_older:
            oldest = cv2.cvtColor(older, cv2.COLOR_BGR2GRAY)
            past = cv2.calcOpticalFlowFarneback(
                previous, oldest, None, 0.5, 3, 13, 3, 5, 1.2, 0
            )
            yy, xx = np.indices(gray.shape, dtype=np.float32)
            corroboration = cv2.remap(
                residual(-past[:, :, 0]),
                xx + flow[:, :, 0],
                yy + flow[:, :, 1],
                cv2.INTER_LINEAR,
            )
            amplitude *= np.where(dx * corroboration > 0.35, 1.0, 0.5)
        # Ignore sky, bumper and distant side scenery. A lower threshold in
        # a low-noise scene still has an absolute pixel-displacement floor.
        roi = amplitude[65:131, 34:277]
        cutoff = max(1.3, float(np.median(roi)) * 3.5)
        mask = (roi >= cutoff).astype(np.uint8)
        count, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if area < 8 or area > 1100 or h < 3 or w > 70 or h > 50:
                continue
            ys, xs = np.nonzero(ids[y : y + h, x : x + w] == i)
            xs, ys = xs + x + 34, ys + y + 65
            peak = float(np.quantile(amplitude[ys, xs], 0.8))
            cx, cy = float(np.median(xs)), float(np.median(ys))
            angle = math.degrees(math.atan2(cx - 155.5, 333.5))
            speed = math.degrees(math.atan2(float(np.median(dx[ys, xs])), 333.5)) / 0.4
            priority = peak * min(1.0, math.sqrt(int(area)) / 9) / (1 + abs(angle) / 24)
            patches.append((priority, cx, cy, round(angle, 1), round(speed, 1)))
    patches.sort(reverse=True)
    patches = patches[:3]
    upright = _upright_features(front, history, state["instruments"])
    fx, fy = patches[0][1:3] if patches else (155.5, 100)
    if upright:
        fx = upright[0][1][0] * 311 / 432
        fy = upright[0][1][1] * 175 / 243
    # 120x68 sensor pixels replace a formerly empty 216x122 mosaic tile.
    x = int(np.clip(round(fx * 432 / 311 - 60), 0, 312))
    y = int(np.clip(round(fy * 243 / 175 - 34), 0, 175))
    mosaic[243:365, 648:864] = cv2.resize(front[y : y + 68, x : x + 120], (216, 122))
    state["frontMotion"] = {
        "historyAvailable": bool(np.max(history) > 12),
        "cropCenterBearingDeg": round(math.degrees(math.atan2(x + 60 - 216, 463)), 1),
        "uprights": [entry[2] for entry in upright],
        "patches": [{"bearingDeg": p[3], "relativeDegS": p[4]} for p in patches],
    }
    ok, encoded = cv2.imencode(".jpg", mosaic, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise RuntimeError("Could not encode the camera motion crop")
    return encoded.tobytes(), header + "\n" + DESCRIPTION + json.dumps(
        state, separators=(",", ":"), allow_nan=False
    )
