"""Convert a camera estimate of sustainable acceleration into a checked D1 cruise option."""

import math

from drivers.local_vision import clearance_budget as chassis
from drivers.local_vision import visual_reserve as camera
from drivers.local_vision.cruise import following_speed_after_step
from drivers.local_vision.trajectory_planner import pedal_acceleration

FILE = "follow-window.safetensors"
SCHEMA = "westward-follow-window-v1"
WIDTH = 178
RESERVE_FILE = "coasting-window.safetensors"
RESERVE_SCHEMA = "westward-coasting-window-v1"
RESERVE_THRESHOLD = 0.90
RESERVE_WIDTH = WIDTH + 6
DAMPED_FILE = "damped-follow.safetensors"
DAMPED_SCHEMA = "westward-damped-follow-v1"


def load(path):
    if (path / DAMPED_FILE).exists():
        if (path / FILE).exists():
            raise ValueError("Competing follow-window models")
        model = {
            "damped": camera.load(
                path / DAMPED_FILE, path / chassis.WEIGHTS, schema=DAMPED_SCHEMA, width=WIDTH
            )
        }
        if (path / RESERVE_FILE).exists():
            model["reserve"] = camera.load(
                path / RESERVE_FILE, path / DAMPED_FILE, schema=RESERVE_SCHEMA, width=RESERVE_WIDTH
            )
        return model
    if (path / RESERVE_FILE).exists():
        raise ValueError("Missing base following model")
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


def damped(x, forecast):
    """Keep the new pedal closer to measured acceleration on both sides of a reversal."""
    v, g, u, acc = x[:4]
    old = v - x[139]
    cap = v + x[141]
    if v >= cap or v < 1.5 or x[9] or not x[10]:
        return
    base = pedal_acceleration(v, old)
    # A higher demand still has to pass the original increasing-demand
    # check. Only soften a drop that was larger than the prediction.
    if forecast > base:
        q = demand(x, forecast)
        if q and q[1] < acc + abs(base - acc) and acc > base:
            return q
        return
    if (
        base - forecast < 0.8
        or base < 1.0
        or acc > base - 0.5
        or u > v + 1.5
        or u < 0.5
        or g < 5
        or g > 2.7 + v * 2
    ):
        return
    # The driver can trim up to 1 m/s² of new throttle. It cannot turn
    # this signal into braking, nor request a higher target speed.
    upper = max(0.0, base - 1.0, base + 0.65 * (forecast - base), acc)
    if base - upper < 0.25:
        return
    t = v + upper / (2.4 if old >= 5 else 1.2)
    # Stay on the same side of the pedal gain transition. Round up
    # to preserve the lower bound on supported acceleration.
    if old >= 5:
        t = max(t, 5.0)
    t = math.ceil(t * 100) / 100
    step = pedal_acceleration(v, t)
    if (
        t >= old
        or t > cap
        or t < 1.25
        or step > base - 0.2
        or step < max(0.0, base - 1.0 - 1.0e-6)
        or abs(step - acc) >= abs(base - acc)
    ):
        return
    return t, step


def reserve_features(x):
    v, g = x[:2]
    need = chassis.budget(v, 0.0)
    return (
        *x,
        need,
        need - g,
        need - x[152],
        need - x[161],
        g - chassis.budget(v, 0.0, 6.4, 0.25),
        g - 2.7 - 1.3 * v,
    )


def soften(x, forecast, support):
    """Limit one negative step after an apparent large drop in the leader's speed."""
    v, g, u, a = x[:4]
    drop = x[139]
    # Preserve the measured stop behind an immobile body, using the
    # existing hard-brake allowance even with *zero* motion credit.
    if (
        v < 4.5
        or x[141] <= 0
        or drop <= 0.5
        or u >= v - 1.5
        or g < 2.7 + 1.3 * v
        or x[142]
        or x[9]
        or chassis.budget(v, 0.0, 6.4, 0.25) + 0.25 > g
        or support < RESERVE_THRESHOLD
    ):
        return
    old = v - drop
    base = pedal_acceleration(v, old)
    if g > 2.7 + 0.65 * v + v * v / 9:
        base = max(base, min(-0.85, a - 1.1))
    upper = min(-0.1, base + 1.4, forecast)
    t = math.floor((v + upper / 1.2) * 100) / 100
    step = pedal_acceleration(v, t)
    if t > max(1.25, old + 0.12) and base + 0.25 <= step <= upper + 1e-6:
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
    smooth = isinstance(model, dict)
    forecast = camera.raw_score(model["damped"] if smooth else model, x)
    offer = damped(x, forecast) if smooth else demand(x, forecast)
    if smooth and "reserve" in model and "brakeReserveAfterS" not in plan and "stopBeforeM" not in plan:
        support = camera.probability(model["reserve"], reserve_features(x))
        relief = soften(x, forecast, support)
        if relief and (not offer or relief[1] > offer[1]):
            target, step = relief
            camera.sweep(
                planner,
                prior,
                packet,
                scene,
                harness,
                target,
                float(x[0] + 0.2 * step),
                support,
                "coasting window",
                estimatedAccelerationMps2=forecast,
            )
            if "paceEvidence" in scene["plans"][1]:
                return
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
            "damped following estimate" if smooth else "one-second following estimate",
            estimatedAccelerationMps2=forecast,
        )
