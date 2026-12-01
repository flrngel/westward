"""D1 chooses a maneuver from reconstructed road observations and vehicle instruments."""

import io
import hashlib
import math
import base64

from PIL import Image
from huggingface_hub import snapshot_download
import numpy as np
import mlx.core as mx
from mlx_vlm import load

from .drive import MODEL, REVISION
from .cruise import MPS_PER_MPH
from .sensor_harness import SensorHarness
from .memory_pressure import require_headroom

from .road_scene import CODES
from .trajectory_planner import DESCRIPTIONS, TrajectoryPlanner
from .scene_view import draw_scene


def queue_hold(previous, gap, speed, lead_speed):
    if gap is None or gap > 5.5 or lead_speed > 1.5:
        return False
    if gap < 3.8 and speed < 1.3 and lead_speed < 0.8:
        return True
    return previous


class SensorPolicy:
    def __init__(self, itinerary, *, harness=None):
        require_headroom()
        # MLX otherwise sizes its reusable Metal pool against the whole device.
        mx.set_memory_limit(4 * 1024**3)
        mx.set_cache_limit(128 * 1024**2)
        self.harness = harness if harness is not None else SensorHarness(itinerary)
        self.queue_hold = False
        self.planner = TrajectoryPlanner()
        path = snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=["*.safetensors", "*.json", "*.jinja"],
        )
        self.model = load(path)[0]

    def decide(self, jpeg, samples):
        packet = self.harness.observe(jpeg, samples)
        vehicle, vision, nav = packet["vehicle"], packet["vision"], packet["routeEstimate"]
        speed = vehicle["wheelSpeedMps"]
        closing = vision["closingMps"]
        self.queue_hold = queue_hold(
            self.queue_hold,
            vision["frontGapM"],
            max(0.0, speed),
            max(0.0, speed - closing) if closing is not None else 0.0,
        )
        grid, crossing, edges = self.harness.ground, self.harness.crossing, self.harness.edges
        scene = self.planner.plan(
            packet,
            self.harness.route,
            grid,
            crossing,
            edges,
            self.harness.time,
            self.queue_hold,
            self.harness.vectors,
        )
        allowed = {p["name"]: p for p in scene["plans"] if p["allowed"]}
        criteria = {k: DESCRIPTIONS[k] for k in allowed}
        # All local tracks remain in the visual scene and collision checks.
        # Bound the language context while preserving forward and crossing risks.
        conflicts = {c["actor"] for c in scene["conflicts"]}

        def relevance(actor):
            x, z = actor["at"]
            priority = actor["id"] in conflicts or actor["relation"] in (
                "ahead in lane",
                "in crosswalk",
                "crossing path",
            )
            return (not priority, abs(x) + abs(z))

        described = sorted(scene["actors"], key=relevance)[:12]

        # Describe the nearest forward boundaries; the raster retains the
        # full road network around the car, including side streets.
        def boundary_distance(line):
            (x, z), (u, v) = line["points"]
            return (max(z, v) < 0, min(math.hypot(x, z), math.hypot(u, v)))

        boundaries = sorted(scene["map"]["boundaries"], key=boundary_distance)[:16]
        inputs = {
            "task": "Drive toward Nike. Left image: synchronized cameras. Right image: ego-forward camera-derived road "
            "map. Bright lane marks are camera observations; dotted boundaries are pre-trip map priors. "
            "A dark mapped lane may be occluded. Select a feasible trajectory. "
            "A sustained stationary vehicle across the front can be given room if the rear path is verified.",
            "vehicle": vehicle,
            "navigation": nav,
            "road": {
                k: scene[k]
                for k in (
                    "road",
                    "location",
                    "junction",
                    "crosswalk",
                    "signal",
                    "rule",
                    "blockedForS",
                    "rearRoadSupport",
                    "occludedSides",
                    "conflicts",
                )
            },
            "interactions": [
                {k: a[k] for k in ("id", "kind", "at", "relation", "forecast", "footprint", "ageS")}
                for a in described
            ],
            "corridor": {
                "description": "Active travel lane after any accepted lane change. Actor relations use this lane.",
                "offsetFromItineraryM": scene["laneOffsetFromItineraryM"],
                "columns": [
                    "centerRightM",
                    "forwardM",
                    "leftEdgeRightM",
                    "rightEdgeRightM",
                    "leftSource",
                    "rightSource",
                ],
                "sections": scene["lane"][::2],
                "boundaries": [{k: v for k, v in b.items() if k != "evidence"} for b in boundaries],
            },
            "forecastFrame": "Fixed at the current ego pose. Positions are [right m, forward m]. "
            "Actor forecasts and ego trajectory samples correspond to 1, 2 and 3 seconds.",
            "maneuvers": [
                {
                    "name": p["name"],
                    "allowed": p["allowed"],
                    "targetMps": p["targetMps"],
                    "egoForecast": [[x, z] for _, x, z in p["timed"][3::4]],
                    "reason": p["reason"],
                    "conflict": p["conflict"],
                }
                for p in scene["plans"]
            ],
        }
        # D1 accepts a single image with all camera tiles and an orthographic
        # reconstruction. The reconstruction contains no operator pixels.
        with Image.open(io.BytesIO(jpeg)) as sheet:
            media = Image.new("RGB", (864, 360), (20, 27, 33))
            media.paste(sheet.convert("RGB").resize((624, 264), Image.Resampling.BILINEAR), (0, 48))
        texture = self.harness.surface.texture
        view = Image.fromarray(draw_scene(grid, scene, texture=texture))
        media.paste(view.resize((240, 360), Image.Resampling.BILINEAR), (624, 0))
        query = {
            "maneuver": {
                "type": "choice",
                "instructions": "Select the trajectory for the next interval. The planner has already checked each "
                "offered path against predicted traffic and limited its speed for braking distance and signals. "
                "On a visible lane choose proceed, or follow when speed is limited by a lead. Choose creep for "
                "uncertain visibility. A queue alongside can be passed in your own clear lane. Approach a distant "
                "red light at the proposed braking-limited speed and stop at its line. To pass a slow queue, "
                "choose an offered lane change when its gap is verified. Yield when entering the path would "
                "interfere with another road user or a stop control.",
                "criteria": criteria,
            }
        }
        if len(allowed) == 1:
            query = {
                "priority": {
                    "type": "choice",
                    "instructions": "What explains the need to hold here?",
                    "criteria": {
                        "road_user": "A road user occupies the intended path.",
                        "control": "A traffic control calls for stopping.",
                        "visibility": "The drivable path cannot be verified.",
                    },
                }
            }
        answers = self.model.system_one(inputs, query, media=[media])["answers"]
        preference = answers.get("maneuver", {}).get("choice")
        choice, scores = self.planner.rank(allowed, answers, scene)
        plan = allowed[choice]
        self.planner.accept(choice, self.harness.time, nav["stationM"])
        target = plan["targetMps"]
        gear = vehicle["gear"]
        # Come to rest before shifting; continue to hold the brake during a shift.
        wanted = "R" if choice == "back_off" else "D"
        shifting = gear != wanted
        if shifting and abs(speed) > 0.055:
            wanted = gear
        look = max(4.5, min(13.0, 4.2 + 0.52 * abs(speed)))
        path = plan["path"]
        if choice in ("back_off", "yield") or shifting:
            steer = 0.0
        else:
            right = float(np.interp(look, [p[1] for p in path], [p[0] for p in path]))
            curve = 2 * right / max(1.0, right**2 + look**2)
            steer = min(1.0, max(-1.0, math.degrees(math.atan(2.8 * curve)) * 14.5 / 450))
        uphill = -9.81 * math.sin(math.radians(vehicle["pitchDeg"])) * (-1 if wanted == "R" else 1)
        force = 1.20 * (abs(target) - abs(speed)) + uphill + 0.92 + 0.0024 * speed**2
        throttle = (
            min(0.78, max(0.0, force / (0.92 + 4.8 * max(0.18, 1 - abs(speed) / 54))))
            if abs(target) > 0.10
            else 0.0
        )
        brake = min(1.0, max(0.0, -force / 8.5)) if abs(target) > 0.10 else 0.92
        if shifting:
            throttle, brake = 0.0, 0.92
        command = dict(steer=round(steer, 4), throttle=round(throttle, 4), brake=round(brake, 4))
        if plan["indicator"] != "off":
            command["indicator"] = plan["indicator"]
        if wanted != gear:
            command["gear"] = wanted
        label = choice.replace("_", " ").title()
        summary = scene["rule"] or ("Follow " + nav["street"])
        png = io.BytesIO()
        Image.fromarray(draw_scene(grid, scene, choice, texture=texture)).save(png, format="PNG")
        camera_ground = io.BytesIO()
        Image.fromarray(texture).save(camera_ground, format="PNG")
        scene["groundTexturePng"] = base64.b64encode(camera_ground.getvalue()).decode("ascii")
        scene["surfaceRows"] = ["".join(CODES[v] for v in row) for row in grid]
        scene["selected"] = choice
        scene["modelPreference"] = preference
        scene["trajectoryScores"] = scores
        scene["gridSpec"] = {
            "cellM": 0.30,
            "topLeftCellCenter": [-14.25, 33.45],
            "columnAxis": "right",
            "rowAxis": "backward",
            "classes": dict(
                zip(
                    CODES,
                    ("unknown", "road", "sidewalk", "occluded", "white paint", "yellow paint", "crosswalk"),
                )
            ),
        }
        scene["forecastSeconds"] = [1, 2, 3]
        detail = dict(
            modelInput=inputs,
            modelViewSHA256=hashlib.sha256(media.tobytes()).hexdigest(),
            answers=answers,
            observation=packet,
            roadScene=scene,
            plannerState=self.planner.state(),
            guard=scene["rule"] if len(allowed) == 1 else None,
            targetMph=target / MPS_PER_MPH,
        )
        self.scene_png = png.getvalue()
        return command, label, summary, detail
