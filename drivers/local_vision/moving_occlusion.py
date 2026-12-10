"""Recognize previously photographed asphalt underneath one currently moving vehicle."""

import base64
import math
import cv2
import numpy as np
from .road_scene import ROAD, WHITE, OCCLUDED, cell_at


class MovingOcclusion:
    def __init__(self, scene, vision, vehicle, grid):
        self.grid = grid
        self.recent = None
        self.cars = []
        gap = vision["frontGapM"]
        if (
            gap is None
            or not vision.get("rangeObserved")
            or vision.get("provisionalRange")
            or vision.get("rearBrakeFaces")
            or vision.get("trackedRearPanel")
            or vision["closingMps"] is None
            or vehicle["wheelSpeedMps"] - vision["closingMps"] < 1.6
            or abs(vehicle["yawRateDegS"]) > 7
            or scene["stopPositionM"] is not None
            or scene["crosswalk"]
            or scene["occludedSides"]
            or scene.get("laneEndAheadM") is not None
        ):
            return
        for a in scene["actors"]:
            sh = a["footprint"]
            observed = a.get("observedFootprint") or sh
            evidence = a.get("trackEvidence") or {}
            motion = evidence.get("motionMps")
            if not (
                a["kind"] in ("car", "truck", "bus")
                and a["relation"] == "ahead in lane"
                and not a.get("cycleAmbiguous")
                and a["ageS"] <= 0.015
                and len(a["views"]) >= 2
                and a["forecast"]
                and motion
                and motion[1] > 1.5
                and abs(motion[0]) < 0.55
                and evidence.get("observedForS", 0) >= 0.6
                and sh.get("axisDeg") is not None
                and abs(math.sin(math.radians(sh["axisDeg"]))) < 0.24
                and observed.get("axisDeg") is not None
                and abs(math.sin(math.radians(observed["axisDeg"]))) < 0.24
                and math.dist(sh["center"], observed["center"]) < 0.65
                and abs(a["forecast"][0][0] - a["at"][0]) < 0.7
                and a["forecast"][0][1] - a["at"][1] > 1.2
            ):
                continue
            near = sh["center"][1] - 0.5 * sh["lengthM"] - 2.33
            if abs(near - gap) > max(1.1, 0.09 * gap):
                continue
            self.cars.append((sh, observed))
        if len(self.cars) != 1:
            return
        encoded = scene["map"].get("recentSurfacePng")
        if not encoded:
            return
        recent = cv2.imdecode(
            np.frombuffer(base64.b64decode(encoded), "u1"), cv2.IMREAD_GRAYSCALE
        )
        if recent is None or recent.shape != grid.shape:
            raise ValueError("Malformed registered camera ground")
        self.recent = recent

    def supports(self, x, z, t):
        if self.recent is None or t < 1.0 or cell_at(self.grid, x, z) != OCCLUDED:
            return False
        good = (ROAD, WHITE)
        for dx, dz in ((0, 0), (-0.3, 0), (0.3, 0), (0, -0.3), (0, 0.3)):
            k = cell_at(self.grid, x + dx, z + dz)
            if not (
                k in good
                or (k == OCCLUDED and cell_at(self.recent, x + dx, z + dz) in good)
            ):
                return False
        # Restrict this evidence to the measured body itself; do not reclassify
        # arbitrary occlusion in its shadow or behind it. Both raw and filtered
        # rectangles must cover this ground location.
        for sh in self.cars[0]:
            a = math.radians(sh["axisDeg"])
            dx = x - sh["center"][0]
            dz = z - sh["center"][1]
            if (
                abs(math.cos(a) * dx - math.sin(a) * dz) > sh["widthM"] / 2
                or abs(math.sin(a) * dx + math.cos(a) * dz) > sh["lengthM"] / 2
            ):
                return False
        return True
