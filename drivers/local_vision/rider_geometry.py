"""Match a rider's torso to the cycle underneath it in calibrated camera images."""

import math

import numpy as np


def cycle_pixels(boxes, semantic):
    """Require a human upper body and a separate cycle region at its base."""
    for name, (x, y, w, h) in boxes.items():
        if name not in semantic or w < 4 or h < 10:
            continue
        labels = semantic[name]
        left, right = max(0, math.floor(x)), min(labels.shape[1], math.ceil(x + w))
        if right <= left:
            continue
        top, split, bottom = (max(0, round(y + f * h)) for f in (0, 0.53, 1.16))
        upper, lower = labels[top:split, left:right], labels[split:bottom, left:right]
        if upper.size < 12 or lower.size < 12 or np.mean((upper == 11) | (upper == 12)) < 0.30:
            continue
        for label, kind in ((18, "bicycle"), (17, "motorcycle")):
            rows, cols = np.where(lower == label)
            if (len(cols) >= max(8, lower.size * 0.12) and np.ptp(cols) >= 0.32 * w
                    and np.ptp(rows) >= max(2, 0.09 * h) and np.mean(upper == label) < 0.10):
                return kind
    return None


def aligned_views(person, bike, project, semantic):
    """Count lenses that put the torso above the same pair of wheels."""
    aligned = set()
    corroborated = False
    position = np.array([bike["rightM"], bike["forwardM"]])
    for source, box in person["imageBoxes"].items():
        for target, (x, y, w, h) in bike["imageBoxes"].items():
            if source == target:
                l, t, bw, bh = box
                r, b = l + bw, t + bh
            else:
                rect = project({"camera": source, "box": box, "p": position}, target)
                if rect is None:
                    continue
                l, t, r, b = rect
            bw, bh = r - l, b - t
            if (bw >= 3 and bh >= 7 and t + 0.23 * bh < y < b
                    and b <= y + 1.12 * h and abs((l + r - 2 * x - w) / 2) < 0.4 * w
                    and min(r, x + w) - max(l, x) >= 0.65 * min(bw, w)):
                aligned.add(source)
                if source != target and cycle_pixels({target: (l, t, bw, bh)}, semantic) == bike["kind"]:
                    corroborated = True
    return aligned, corroborated


def associate_riders(rows, semantic, project, previous, now):
    bikes = [r for r in rows if r["kind"] in ("bicycle", "motorcycle")]
    merged = {}
    for person in (r for r in rows if r["kind"] == "pedestrian"):
        tid = person["id"]
        seen, kind, bike_id = previous.get(tid, (-math.inf, None, None))
        fresh = person["ageS"] < 0.001
        mask = cycle_pixels(person["imageBoxes"], semantic) if fresh else None
        options = []
        for bike in bikes:
            distance = math.hypot(person["rightM"] - bike["rightM"], person["forwardM"] - bike["forwardM"])
            paired = bike_id == bike["id"] and now - seen <= 0.601
            if paired and not fresh:
                # The old torso exposure belongs to this cycle. Independent
                # extrapolation of its elevated feet can separate the tracks.
                options.append((0, distance, bike["id"], bike))
                continue
            if distance > min(4, 1.6 + 0.16 * math.hypot(bike["rightM"], bike["forwardM"])):
                continue
            # Predicted boxes come from an old exposure. Reuse only a known
            # pairing while its two positions still agree.
            if not fresh or bike["ageS"] >= 0.001:
                if paired:
                    options.append((0, distance, bike["id"], bike))
                continue
            lenses, corroborated = aligned_views(person, bike, project, semantic)
            if lenses and (len(lenses) >= 2 or mask == bike["kind"] or corroborated or paired):
                options.append((-len(lenses), distance, bike["id"], bike))
        if options:
            target = min(options)[-1]
            merged[tid] = target
            target["riderObserved"] = True
            if fresh and target["ageS"] < 0.001:
                previous[tid] = (now, target["kind"], target["id"])
        elif fresh and mask and (len(person["imageBoxes"]) >= 2 or kind == mask and now - seen <= 0.6):
            person["kind"], person["riderObserved"] = mask, True
            previous[tid] = (now, mask, bike_id)
        elif now - seen <= 0.6:
            person["kind"], person["riderObserved"] = kind, True
    return merged
