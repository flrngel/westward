"""Register pre-trip way geometry to camera paint and retain recent static observations."""

import math

import cv2
import numpy as np

from .road_scene import CELL, GROUND, WALK, WHITE, YELLOW, X, XX, Z, ZZ


class LocalRoadMap:
    def __init__(self, ways):
        self.ways = ways
        self.ends = np.asarray([w["range"][1] for w in ways])
        self.pose = None
        self.time = 0
        self.surface = np.zeros(XX.shape, np.uint8)
        self.age = np.full(XX.shape, 99, np.float32)

    def update(self, live, route, now):
        x, z, yaw = route.x, route.z, route.heading
        if self.pose is not None:
            px, pz, pyaw = self.pose
            dx, dz = x - px, z - pz
            turn = yaw - pyaw
            last_x = math.cos(turn) * XX + math.sin(turn) * ZZ + math.cos(pyaw) * dx - math.sin(pyaw) * dz
            last_z = -math.sin(turn) * XX + math.cos(turn) * ZZ + math.sin(pyaw) * dx + math.cos(pyaw) * dz
            u = ((last_x - X[0]) / CELL).astype(np.float32)
            v = ((Z[0] - last_z) / CELL).astype(np.float32)
            self.surface = cv2.remap(self.surface, u, v, cv2.INTER_NEAREST)
            self.age = cv2.remap(self.age, u, v, cv2.INTER_NEAREST, borderValue=99) + (now - self.time)
        static = np.isin(live, [*GROUND, WALK])
        self.surface[static] = live[static]
        self.age[static] = 0
        self.surface[self.age > 4] = 0
        self.time, self.pose = now, (x, z, yaw)
        return self.vectors(route)

    def vectors(self, route):
        s, c = math.sin(route.heading), math.cos(route.heading)
        origin = np.array([route.x, route.z])
        rotation = np.array([[c, s], [-s, c]])
        result, roadbeds, options = [], [], []
        start = self.ends.searchsorted(route.station - 42)
        end = self.ends.searchsorted(route.station + 45) + 1
        for way in self.ways[start:end]:
            if way["range"][0] > route.station + 45:
                break
            options.append(
                dict(
                    range=[round(s - route.station, 2) for s in way["range"]],
                    shifts=way.get("shifts", []),
                    pitch=way.get("pitch", 3.2),
                )
            )
            a, b = (np.asarray(way[k]) - origin for k in ("start", "end"))
            a, b = a @ rotation, b @ rotation
            length = np.linalg.norm(b - a)
            if length < 0.05:
                continue
            axis = (b - a) / length
            normal = np.array([axis[1], -axis[0]])
            station = -a @ axis
            lo, hi = max(0.0, station - 45), min(length, station + 45)
            if hi <= lo:
                continue
            distances = np.linspace(lo, hi, max(2, math.ceil((hi - lo) / 1.3) + 1))
            base = a + distances[:, None] * axis
            limits = sorted(off for off, _ in way["offsets"])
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
                points = nominal + shift * normal
                # Preserve actual supporting measurements; dashed gaps remain inferred.
                support = hit[:, j] if confirmed else np.zeros(len(points), bool)
                observed = np.flatnonzero(support)
                result.append(
                    dict(
                        kind=kind,
                        points=np.round(points[[0, -1]], 2).tolist(),
                        source="paint/curb + map" if confirmed else "map prior",
                        evidence=np.round(points[observed], 2).tolist(),
                    )
                )
        return dict(boundaries=result, roadbeds=roadbeds, laneOptions=options)
