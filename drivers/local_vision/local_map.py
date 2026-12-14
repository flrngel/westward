"""Register pre-trip way geometry to camera paint and retain recent static observations."""

import base64
import math
from collections import deque

import cv2
import numpy as np

from .road_scene import CELL, GROUND, OCCLUDED, ROAD, WALK, WHITE, YELLOW, X, XX, Z, ZZ


# The central forward strip is in ego coordinates. A bend can leave this strip.
SURFACE_BANDS = [(near, far, (abs(XX) < 1.8) & (ZZ >= near) & (ZZ < far))
                 for near, far in ((2.5, 8), (8, 18), (18, 33))]


def camera_surface_bands(live, recent, age):
    bands = []
    for near, far, area in SURFACE_BANDS:
        current = live[area]
        remembered = recent[area]
        seconds = age[area]
        observed = np.isin(current, (*GROUND, WALK))
        memory = remembered != 0
        # Confidence in surface evidence decays with both projection range and time.
        # A measured or remembered road cell can still be occupied by an actor.
        support = (observed + memory * np.exp(-seconds/2.0)) / (1 + (ZZ[area]/35)**2)
        bands.append(dict(forwardRangeM=[near, far],
                          livePavementFraction=round(float(np.isin(current, GROUND).mean()), 2),
                          liveSidewalkFraction=round(float((current == WALK).mean()), 2),
                          occludedFraction=round(float((current == OCCLUDED).mean()), 2),
                          historyPavementFraction=round(float(np.isin(remembered, GROUND).mean()), 2),
                          historyAgeS=round(float(np.mean(seconds[memory])), 2) if memory.any() else None,
                          evidenceWeight=round(float(support.mean()), 2)))
    return bands


def through_median(markings):
    """Fit the yellow stripe beside the car using separate front and rear observations."""
    front, rear = [], []
    for mark in markings:
        if mark["kind"] != "yellow":
            continue
        (ax, az), (bx, bz) = sorted(mark["points"], key=lambda p: p[1])
        if bz - az < 3 or abs(bx - ax) > 0.12 * (bz - az):
            continue
        slope = (bx - ax) / (bz - az)
        intercept = ax - slope * az
        if not -2.8 < intercept < -0.4:
            continue
        if mark["view"].startswith("front-") and az <= 6 and bz >= 5:
            front.append((intercept, slope))
        if mark["view"] in ("rear", "left-repeater") and az <= -4 and bz >= -5:
            rear.append((intercept, slope))
    matches = [line for line in front if any(
        abs(line[0] - other[0]) < 0.28 and abs(line[1] - other[1]) < 0.045 for other in rear
    )]
    if not matches or max(p[0] for p in matches) - min(p[0] for p in matches) > 0.45:
        return None
    return np.median(matches, axis=0)


def register_diverging_median(nominal, axis, normal, shift, markings):
    """Disambiguate two nearby yellow lines at a fork using their image-space directions."""
    length = float((nominal[-1] - nominal[0]) @ axis)
    aligned = []
    diverges = False
    for mark in markings:
        if mark["kind"] != "yellow":
            continue
        relative = np.asarray(mark["points"]) - nominal[0]
        along, across = relative @ axis, relative @ normal
        span = along[1] - along[0]
        if abs(span) < 1.4:
            continue
        slope = (across[1] - across[0]) / span
        start, end = min(along), max(along)
        low, high = max(0.0, start), min(length, end)
        if high < low - 1.8:
            continue
        at = (low + high) / 2
        offset = across[0] + slope * (at - along[0])
        if high - low > 0.7 and 0.055 < abs(slope) < 0.35 and abs(offset - shift) < 0.28:
            diverges = True
        if abs(span) >= 3 and abs(slope) < 0.04 and abs(offset) < 0.95:
            aligned.append((offset, mark["view"], low, high))
    if not diverges:
        return None
    for offset, _, _, _ in aligned:
        group = [row for row in aligned if abs(row[0] - offset) < 0.18]
        if len({row[1] for row in group}) < 2 or max(row[3] - row[2] for row in group) < 1.6:
            continue
        measured = float(np.median([row[0] for row in group]))
        if abs(measured - shift) < 0.36 or any(abs(row[0] - measured) > 0.36 for row in aligned):
            continue
        evidence = []
        for _, _, low, high in group:
            if high - low >= 0.7:
                for at in np.linspace(low, high, math.ceil(high - low) + 1):
                    evidence.append(nominal[0] + at * axis + measured * normal)
        return measured, np.round(evidence, 2).tolist()
    return None


class LocalRoadMap:
    def __init__(self, ways, surroundings=()):
        self.ways = ways
        self.ends = np.asarray([w["range"][1] for w in ways])
        self.sections = []
        for way in ways:
            path = way.get("spine") or [way["start"], way["end"]]
            self.sections.append([{**way, "start": a, "end": b} for a, b in zip(path, path[1:])])
        self.nearby = {}
        for way in surroundings:
            a, b = np.array([way["start"], way["end"]]) / 64
            lo, hi = np.floor(np.minimum(a, b)).astype(int), np.floor(np.maximum(a, b)).astype(int)
            for i in range(lo[0], hi[0] + 1):
                for j in range(lo[1], hi[1] + 1):
                    self.nearby.setdefault((i, j), []).append(way)
        self.keyframes = deque(maxlen=8)
        self.surface = np.zeros(XX.shape, np.uint8)
        self.age = np.full(XX.shape, 99, np.float32)

    def update(self, live, route, now, markings=()):
        x, z, yaw = route.inertial_pose()
        static = np.isin(live, [*GROUND, WALK])
        self.surface.fill(0)
        self.age.fill(99)
        road_votes = np.zeros_like(live)
        walk_votes = np.zeros_like(live)
        while self.keyframes and self.keyframes[0][0] < now - 4:
            self.keyframes.popleft()
        # Remap each immutable exposure directly. Repeated nearest-cell warps
        # lose sub-cell motion and leave false curbs behind a slowly moving car.
        for when, px, pz, pyaw, measured in self.keyframes:
            dx, dz = x - px, z - pz
            turn = yaw - pyaw
            last_x = math.cos(turn) * XX + math.sin(turn) * ZZ + math.cos(pyaw) * dx - math.sin(pyaw) * dz
            last_z = -math.sin(turn) * XX + math.cos(turn) * ZZ + math.sin(pyaw) * dx + math.cos(pyaw) * dz
            u = ((last_x - X[0]) / CELL).astype(np.float32)
            v = ((Z[0] - last_z) / CELL).astype(np.float32)
            seen = cv2.remap(measured, u, v, cv2.INTER_NEAREST)
            road_votes += np.isin(seen, GROUND)
            walk_votes += seen == WALK
            valid = seen != 0
            self.surface[valid] = seen[valid]
            self.age[valid] = now - when
        uncertain = (road_votes > 0) & (walk_votes > 0) & (road_votes == walk_votes)
        self.surface[uncertain] = 0
        self.surface[walk_votes > road_votes] = WALK
        self.surface[(road_votes > walk_votes) & (self.surface == WALK)] = ROAD
        self.surface[static] = live[static]
        self.age[static] = 0
        if not self.keyframes or now - self.keyframes[-1][0] >= 0.5:
            self.keyframes.append((now, x, z, yaw, np.where(static, live, 0)))
        vectors = self.vectors(route, markings)
        # Camera history describes the road under an occluder. Only live
        # pixels feed the planner's clearance checks.
        recent = np.where(~static, self.surface, 0)
        recent[np.maximum(road_votes, walk_votes) < 2] = 0
        # A distant ray that struck a vehicle flank can leave apparent asphalt
        # beyond an observed sidewalk. Retire that hidden area from the road
        # estimate until a camera sees it again. Preserve current measurements
        # of parallel streets and the openings at intersections.
        sidewalk = (live == WALK) | ((~static) & (walk_votes >= 2) & (walk_votes > road_votes))
        curb_band = cv2.morphologyEx(sidewalk.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        middle = len(X) // 2
        beyond = np.empty_like(curb_band)
        beyond[:, :middle] = np.maximum.accumulate(curb_band[:, :middle][:, ::-1], axis=1)[:, ::-1]
        beyond[:, middle:] = np.maximum.accumulate(curb_band[:, middle:], axis=1)
        recent[(beyond != 0) & np.isin(recent, GROUND)] = 0
        vectors["cameraSurfaceBands"] = camera_surface_bands(live, recent, self.age)
        ok, png = cv2.imencode(".png", recent)
        if not ok:
            raise ValueError("Could not encode camera surface history")
        vectors["recentSurfacePng"] = base64.b64encode(png).decode("ascii")
        return vectors

    def vectors(self, route, markings=()):
        stripe = through_median(markings)
        s, c = math.sin(route.heading), math.cos(route.heading)
        origin = np.array([route.x, route.z])
        rotation = np.array([[c, s], [-s, c]])
        result, roadbeds, options = [], [], []
        start = self.ends.searchsorted(route.station - 42)
        end = self.ends.searchsorted(route.station + 45) + 1
        along = self.ways[start:end]
        for way in along:
            options.append(
                dict(
                    range=[round(s - route.station, 2) for s in way["range"]],
                    shifts=way.get("shifts", []),
                    pitch=way.get("pitch", 3.2),
                )
            )
        ix, iz = np.floor(origin / 64).astype(int)
        context = {
            id(w): w
            for i in range(ix - 1, ix + 2)
            for j in range(iz - 1, iz + 2)
            for w in self.nearby.get((i, j), ())
        }
        corridor = [w for sections in self.sections[start:end] for w in sections]
        for way in [*corridor, *context.values()]:
            a, b = (np.asarray(way[k]) - origin for k in ("start", "end"))
            a, b = a @ rotation, b @ rotation
            length = np.linalg.norm(b - a)
            if length < 0.05:
                continue
            axis = (b - a) / length
            normal = np.array([axis[1], -axis[0]])
            station = -a @ axis
            if np.linalg.norm(a + np.clip(station, 0, length) * axis) > 48:
                continue
            lo, hi = max(0.0, station - 45), min(length, station + 45)
            if hi <= lo:
                continue
            distances = np.linspace(lo, hi, max(2, math.ceil((hi - lo) / 1.3) + 1))
            base = a + distances[:, None] * axis
            limits = sorted(off for off, _ in way["offsets"])
            if "halfWidth" in way:
                limits = [-way["halfWidth"], way["halfWidth"]]
            roadbeds.append(
                np.round(
                    [
                        base[0] + limits[0] * normal,
                        base[-1] + limits[0] * normal,
                        base[-1] + limits[-1] * normal,
                        base[0] + limits[-1] * normal,
                    ],
                    2,
                ).tolist()
            )
            for offset, kind in way["offsets"]:
                nominal = base + offset * normal
                mask = (
                    (abs(nominal[:, 0]) < X[-1] + 1)
                    & (nominal[:, 1] > Z[-1] - 1)
                    & (nominal[:, 1] < Z[0] + 1)
                )
                nominal = nominal[mask]
                if len(nominal) < 2:
                    continue
                # Fit one transverse displacement per connected line fragment.
                # A row of unrelated bright pixels cannot bend a lane boundary.
                offsets = np.arange(-0.9, 0.91, 0.15)
                samples = nominal[:, None, :] + offsets[None, :, None] * normal
                col = np.rint((samples[:, :, 0] - X[0]) / CELL).astype(int)
                row = np.rint((Z[0] - samples[:, :, 1]) / CELL).astype(int)
                inside = (row >= 0) & (row < len(Z)) & (col >= 0) & (col < len(X))
                row, col = row.clip(0, len(Z) - 1), col.clip(0, len(X) - 1)
                hit = (
                    np.isin(
                        self.surface[row, col],
                        [WALK, WHITE] if kind == "edge" else [YELLOW] if kind == "median" else [WHITE],
                    )
                    & inside
                )
                scores = (hit * np.exp(-self.age[row, col] / 3)).sum(0) - abs(offsets) * 0.55
                j = int(scores.argmax())
                confirmed = hit[:, j].sum() >= 2 and hit[:, j].mean() >= 0.12 and scores[j] >= 1.0
                shift = offsets[j] if confirmed else 0.0
                matched = None
                if confirmed and kind == "median" and markings and np.min(np.linalg.norm(nominal, axis=1)) < 18:
                    matched = register_diverging_median(nominal, axis, normal, shift, markings)
                if matched:
                    shift, evidence = matched
                points = nominal + shift * normal
                # Preserve actual supporting measurements; dashed gaps remain inferred.
                support = hit[:, j] if confirmed else np.zeros(len(points), bool)
                observed = np.flatnonzero(support)
                continuous = (kind == "median" and confirmed and stripe is not None and
                              max(abs(points[0, 1]), abs(points[-1, 1])) < 18 and
                              all(abs(x - stripe[0] - stripe[1] * z) < 0.28 for x, z in points[[0, -1]]))
                result.append(
                    dict(
                        kind=kind,
                        points=np.round(points[[0, -1]], 2).tolist(),
                        source="multiview yellow stripe + map" if matched else "paint/curb + map" if confirmed else "map prior",
                        evidence=evidence if matched else np.round(points[observed], 2).tolist(),
                        **({"frontRearStripe": True} if continuous else {}),
                    )
                )
        return dict(
            boundaries=result,
            roadbeds=roadbeds,
            laneOptions=options,
            includesSurroundings=bool(self.nearby),
        )
