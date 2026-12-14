"""Short-lived camera track estimates in odometry coordinates, downstream of the live safety checks."""

import math


def axis_delta(angle, reference):
    # A fitted rectangle has the same body axis after a 180-degree rotation.
    return (angle - reference + 90) % 180 - 90


class RoadUserHistory:
    def __init__(self):
        self.tracks = {}

    def restore(self, tracks):
        self.tracks = {int(k): v for k, v in tracks.items()}

    def update(self, actors, pose, now, urgent_ids):
        ex, ez, yaw = pose
        sn, cs = math.sin(yaw), math.cos(yaw)
        yaw_deg = math.degrees(yaw)
        self.tracks = {k: v for k, v in self.tracks.items() if 0 <= now - v["seen"] <= 1.0}
        for a in actors:
            if a["kind"] not in ("car", "bus", "truck", "bicycle", "motorcycle", "pedestrian"):
                continue
            raw = a["footprint"]
            x, z = raw["center"]
            distance = math.hypot(x, z)
            age = a["ageS"]
            # A bounded evidence weight, not a calibrated probability of a correct detection.
            weight = (0.35 + 0.65 * a["confidence"]) / (1 + (distance / 28) ** 2)
            weight *= 1.0 if len(a["views"]) > 1 else 0.75
            if raw.get("occludedSide"):
                weight *= 0.65
            weight = max(0.04, min(1.0, weight))
            geometry = raw.get("boxIoU", 0.0)
            strong_axis = bool(
                raw.get("wheelViews")
                or "wheel hub" in raw["source"]
                or "measured travel direction" in raw["source"]
            )
            fit = geometry * min(1.0, 0.60 + 0.17 * len(a["views"]))
            quality = max(weight, fit / (1 + distance / 85), 0.94 if strong_axis else 0.0)
            angle = raw["axisDeg"]
            world_axis = None if angle is None else (angle + yaw_deg) % 180
            wx, wz = ex + cs * x + sn * z, ez - sn * x + cs * z
            previous = self.tracks.get(a["id"])
            velocity = None
            if a["forecast"]:
                velocity = [d - p for d, p in zip(a["forecast"][0], a["at"])]
            vx, vz = velocity or (0.0, 0.0)
            ux, uz = cs * vx + sn * vz, -sn * vx + cs * vz
            seen = now - age
            axis_seen = seen if angle is not None and age <= 0.001 else None
            count = int(age <= 0.001)
            first_seen = seen
            if not previous and age > 0.001:
                world_axis = None
            if previous:
                dt = now - previous["time"]
                px = previous["x"] + dt * previous["vx"]
                pz = previous["z"] + dt * previous["vz"]
                # A new, near-field threat enters at its measured position immediately.
                # Large displacements invalidate position history rather than dragging a ghost.
                fresh = age <= 0.001
                reacquired = (
                    fresh
                    and now - previous["seen"] > 0.65
                    and math.hypot(wx - px, wz - pz) > 3 + 0.12 * distance
                )
                if not reacquired:
                    first_seen = previous["first"]
                    count = previous["count"] + int(fresh)
                    gain = -math.expm1(-dt / (0.055 + 0.40 * (1 - quality)))
                    if not (fresh and a["id"] in urgent_ids):
                        if fresh:
                            # Limit lag relative to a current geometric body fit.
                            error = math.hypot(px - wx, pz - wz)
                            lag = min(1 - gain, (0.18 + 0.75 * (1 - quality)) / max(error, 1e-6))
                            wx, wz = wx + lag * (px - wx), wz + lag * (pz - wz)
                        else:
                            wx, wz = 0.7 * wx + 0.3 * px, 0.7 * wz + 0.3 * pz
                    prior_axis = previous["axis"]
                    if not fresh or angle is None:
                        axis_seen = previous["axisSeen"]
                        world_axis = prior_axis if axis_seen is not None and now - axis_seen <= 0.65 else None
                    elif prior_axis is not None:
                        delta = axis_delta(world_axis, prior_axis)
                        rate = (22 + 68 * quality) * (0.65 if a["stationaryObservedS"] >= 0.4 else 1)
                        if strong_axis:
                            # Wheel geometry resolves a weak single-view side/front ambiguity.
                            # This is a correction of the estimate, not a measured turn rate.
                            rate = 215 if not previous["strongAxis"] else 100
                            gain = max(0.90, gain)
                        world_axis = (prior_axis + max(-rate * dt, min(rate * dt, gain * delta))) % 180
                    if not fresh:
                        ux, uz = previous["vx"], previous["vz"]
            self.tracks[a["id"]] = dict(
                x=wx,
                z=wz,
                vx=ux,
                vz=uz,
                axis=world_axis,
                axisSeen=axis_seen,
                time=now,
                seen=seen,
                first=first_seen,
                count=count,
                strongAxis=strong_axis and age <= 0.001,
            )
            dx, dz = wx - ex, wz - ez
            a["observedFootprint"] = raw
            a["footprint"] = {
                **raw,
                "center": [round(cs * dx - sn * dz, 2), round(sn * dx + cs * dz, 2)],
                "axisDeg": None if world_axis is None else round((world_axis - yaw_deg) % 180, 1),
            }
            a["trackEvidence"] = dict(
                rangeM=round(distance, 1),
                observationAgeS=age,
                observedForS=round(max(0, seen - first_seen), 2),
                exposures=count,
                weight=round(weight * math.exp(-age / 0.55), 2),
                geometryWeight=round(quality * math.exp(-age / 0.55), 2),
                axisAgeS=None if axis_seen is None else round(now - axis_seen, 2),
                motionMps=None if velocity is None else [round(v, 2) for v in velocity],
            )
