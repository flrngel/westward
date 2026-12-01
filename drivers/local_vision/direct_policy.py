"""D1 chooses a maneuver from reconstructed road observations and vehicle instruments."""

import io
import math

from PIL import Image
from huggingface_hub import snapshot_download
import mlx.core as mx
from mlx_vlm import load

from .drive import MODEL, REVISION
from .cruise import MPS_PER_MPH, following_target
from .sensor_harness import SensorHarness
from .memory_pressure import require_headroom

QUESTIONS = {
    "pace": {
        "type": "choice",
        "instructions": "Choose immediate motion for the ego vehicle. Use the fused surround tracks, cornerHazard, wheel speed, in-path gap, signal and people. Brake for a road user entering the swept path. Ease into a moving queue. A light on the itinerary is a location, not a red indication. An object outside the path does not require a stop.",
        "criteria": {
            "cruise": "The path is clear. Travel at the planned speed for this road.",
            "follow": "A vehicle or a cyclist is ahead in our lane. Match its pace at a safe distance.",
            "caution": "A bend, crossing or uncertain visibility calls for a slow approach.",
            "stop": "Stop for an imminent obstacle, a crossing person, or a visible red light at our stop line.",
        },
    },
    "path": {
        "type": "choice",
        "instructions": "Choose the lateral path while following the estimated navigation route. Stay within our lane. Use the surround tracks. Give an encroaching flank clearance only if the opposite side is free.",
        "criteria": {
            "center": "Track the middle of the planned lane.",
            "ease_left": "Give an obstruction on our right extra clearance inside our lane.",
            "ease_right": "Give an obstruction on our left extra clearance inside our lane.",
        },
    },
}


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
        path = snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=["*.safetensors", "*.json", "*.jinja"],
        )
        self.model = load(path)[0]

    def decide(self, jpeg, samples):
        packet = self.harness.observe(jpeg, samples)
        with Image.open(io.BytesIO(jpeg)) as image:
            rgb = image.convert("RGB").resize((640, 270), Image.Resampling.BILINEAR)
        inputs = {
            "task": "Drive from Burnside Bridge to Nike. Front camera is upper left. Distances in metres. "
            "Surround tracks are visible ground-contact estimates in ego coordinates. Positive rightM is right; positive forwardM is forward. Older tracks are predicted. Null means unobserved.",
            **packet,
        }
        answers = self.model.system_one(inputs, QUESTIONS, media=[rgb])["answers"]
        pace, path = answers["pace"]["choice"], answers["path"]["choice"]
        vehicle, scene, route = (
            packet["vehicle"],
            packet["vision"],
            packet["routeEstimate"],
        )
        speed = max(0.0, vehicle["wheelSpeedMps"])
        cap = route["curveSpeedMph"] * MPS_PER_MPH
        gap = scene["frontGapM"]
        closing = scene["closingMps"]
        lead_speed = max(0.0, speed - closing) if closing is not None else 0.0
        target = cap
        if pace == "stop":
            target = 0.0
        elif pace == "caution":
            target = min(cap, 12 * MPS_PER_MPH)
        elif pace == "follow":
            target = following_target(cap, speed, lead_speed, gap) if gap is not None else cap * 0.80
        # Physical stopping envelope for all maneuvers, logged independently of the model choice.
        guard = None
        if gap is not None:
            safe = following_target(cap, speed, lead_speed, gap)
            if safe < target:
                target, guard = safe, "visual headway"
        self.queue_hold = queue_hold(self.queue_hold, gap, speed, lead_speed)
        if self.queue_hold:
            target, guard = 0.0, "stopped lead"
        signal, line = scene["signal"], route["signalAheadM"]
        if signal and signal["aspect"] in ("red", "amber") and line is not None and line < 40:
            stop_speed = math.sqrt(2 * 2.7 * max(0.0, line - 3.0))
            if stop_speed < target:
                target, guard = stop_speed, "camera signal"
        hazard = packet["surround"]["cornerHazard"]
        if hazard:
            target, guard = 0.0, "surround clearance"
        if route["crossTrackM"] > 6 or route["aheadM"] < 0.1:
            target, guard = 0.0, "route estimate lost"
        right = route["rightM"] + {"center": 0.0, "ease_left": -0.30, "ease_right": 0.30}[path]
        curve = 2 * right / max(1.0, right**2 + route["aheadM"] ** 2)
        steer = min(1.0, max(-1.0, math.degrees(math.atan(2.8 * curve)) * 14.5 / 450))
        force = (
            1.20 * (target - speed)
            - 9.81 * math.sin(math.radians(vehicle["pitchDeg"]))
            + 0.92
            + 0.0024 * speed**2
        )
        throttle = (
            min(0.78, max(0.0, force / (0.92 + 4.8 * max(0.18, 1 - speed / 54)))) if target > 0.10 else 0.0
        )
        brake = min(1.0, max(0.0, -force / 8.5)) if target > 0.10 else 0.92
        command = dict(steer=round(steer, 4), throttle=round(throttle, 4), brake=round(brake, 4))
        label = f"{pace.title()} / {path.replace('_', ' ').title()}"
        lane = scene["laneOffsetM"]
        gap_text = f"{gap:.1f} m" if gap is not None else "unknown"
        lane_text = f"{lane:+.2f} m" if lane is not None else "unknown"
        summary = f"Tracks {packet['surround']['trackedCount']}    Lane {lane_text}    Gap {gap_text}    Target {target / MPS_PER_MPH:.0f} mph    {guard or 'Model control'}"
        return (
            command,
            label,
            summary,
            dict(
                modelInput=inputs,
                answers=answers,
                guard=guard,
                targetMph=target / MPS_PER_MPH,
            ),
        )
