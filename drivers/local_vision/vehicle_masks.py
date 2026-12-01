"""Use independent image semantics to split foreground vehicles from the skyline."""

import cv2
import numpy as np


def refine_vehicles(boxes, labels, name):
    height, width = labels.shape
    scale = width / (640 if name in ("front-main", "front-wide") else 320)
    motors, others = [], []
    for box, label, score in boxes:
        if label not in (2, 5, 7):
            others.append((box, label, score))
            continue
        x, y, w, h = np.array(box) * scale
        lo = np.maximum(0, np.floor([x, y]).astype(int))
        hi = np.minimum([width, height], np.ceil([x + w, y + h]).astype(int))
        left, top = lo
        right, bottom = hi
        if right - left < 5 or bottom - top < 5:
            motors.append((score, box, label, score))
            continue
        roi = labels[top:bottom, left:right]
        vehicle = (roi >= 13) & (roi <= 16)
        revised = False
        if vehicle.sum() >= max(18, roi.size * 0.08):
            # Only contract an implausibly large detector edge when the
            # segmenter positively identifies the intervening background.
            py, px = np.nonzero(vehicle)
            x0, x1 = np.quantile(px, [0.015, 0.985])
            y0, y1 = np.quantile(py, [0.015, 0.985])
            bg = np.isin(roi, [0, 1, 2, 3, 4, 8, 9, 10])
            # A car below a facade can acquire a detector box extending up to
            # the skyline. Preserve wheel contact and lateral bearings: the
            # segmenter can mistake a large red van side panel for a wall.
            trim = int(y0)
            if (
                x1 - x0 > 0.35 * (right - left)
                and y1 - y0 > 0.22 * (bottom - top)
                and trim > max(4, 0.19 * (bottom - top))
                and bg[:trim].mean() > 0.80
            ):
                revised = True
                new_top = top + trim - 2
                box = tuple(float(v) / scale for v in (x, new_top, w, y + h - new_top))
        motors.append((score * (0.70 if revised else 1.0), box, label, score))
    if motors:
        # A large false bus box can surround a separately detected sedan.
        # Once their silhouettes agree, keep the original tighter detection.
        keep = cv2.dnn.NMSBoxes([m[1] for m in motors], [float(m[0]) for m in motors], 0.0, 0.49)
        others.extend(tuple(motors[i][1:]) for i in keep)
    return others
