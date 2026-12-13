"""Convert a camera estimate of sustainable acceleration into a checked D1 cruise option."""

import math

from drivers.local_vision import clearance_budget as chassis
from drivers.local_vision import visual_reserve as camera
from drivers.local_vision.cruise import following_speed_after_step
from drivers.local_vision.trajectory_planner import pedal_acceleration

FILE = "follow-window.safetensors"
SCHEMA = "westward-follow-window-v1"
WIDTH = 178


def load(path):
    return camera.load(path / FILE, path / chassis.WEIGHTS, schema=SCHEMA, width=WIDTH)


def demand(x, forecast):
    # State and planner features use SI units, with the speed limit corrected for curves.
    v, g, u = x[:3]
    old = v - x[139]
    cap = v + x[141]
    if not (
        v < cap
        and v >= 1.25
        and x[10]
        and not x[9]
        and g >= 2.7 + (1.2 if cap <= 30 * 0.44704 else 1.4) * v
    ):
        return
    # At lower targets the pedal law uses a different gain. Pick a real
    # set point below the forecast even at that discontinuity.
    base = pedal_acceleration(v, old)
    stop = following_speed_after_step(v, g - 0.6, max(0.0, u - 0.6), 0.2)
    # Require a full following headway even after this exposure if the
    # gap keeps closing. Do not use an opening gap to justify extra pace.
    h = 1.4 if cap <= 30 * 0.44704 else 1.6
    h -= 0.2 * min(1.0, max(0.0, 1 - (v - u) / 1.5)) * min(1.0, max(0.0, (u - 1.5) / 3.0))
    space = (g - 2.7 - 0.2 * max(0.0, v - u) - v * h) / (0.02 + 0.2 * h)
    upper = min(3.55, base + 1.0, (stop - v) * 5, (cap - v) * 5, space, forecast, max(base, x[3]) + 0.65)
    # Let the car coast toward a much slower lead, without increasing
    # its speed. A positive adjustment requires both stopping room
    # and space for the projected headway.
    if u < v - 1.5 or (u < v and base < 0):
        upper = min(upper, 0.0)
    if upper < base + 0.2:
        return
    t = v + upper / (2.4 if upper > 0 else 1.2)
    if upper > 0 and t < 5:
        t = min(4.99, v + upper / 1.2)
    t = math.floor(min(cap, t) * 100) / 100
    step = pedal_acceleration(v, t)
    if step < base + 0.2 or step > upper + 1.0e-6 or chassis.budget(v, step, 6.4, 0.25) > g:
        return
    return t, step


def recheck(model, planner, prior, packet, scene, harness, jpeg):
    plan = scene["plans"][1]
    if not chassis.permits(packet, scene) or any(
        k in plan
        for k in (
            "paceEvidence",
            "corridorEvidence",
            "queuePreviewMps2",
            "arcLead",
            "receivingLimitMps",
            "releaseEvidence",
            "pedalPreview",
            "reserveGain",
            "queueTracking",
        )
    ):
        return
    image = camera.image_features(*camera.crop(jpeg), packet["vision"], packet["vehicle"], plan["path"])
    x = chassis.base_features(packet, scene, image)
    forecast = camera.raw_score(model, x)
    offer = demand(x, forecast)
    if offer:
        target, step = offer
        camera.sweep(
            planner,
            prior,
            packet,
            scene,
            harness,
            target,
            float(x[0] + 0.2 * step),
            forecast,
            "one-second following estimate",
            estimatedAccelerationMps2=forecast,
        )
