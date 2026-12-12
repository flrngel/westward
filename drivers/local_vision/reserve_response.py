"""Wheel response during a short D1 approach that must still permit a complete stop."""

import hashlib

from safetensors import safe_open

FILE = "reserve-response.safetensors"
SCHEMA = "westward-brake-reserve-v1"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return None
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["gain"]:
            raise ValueError("Incompatible reserve response checkpoint")
        gain = f.get_tensor("gain")
    if gain.shape == (2,) and 0.8 <= gain[0] <= 2.4 and 0 <= gain[1] <= 1.6:
        return tuple(map(float, gain))
    if gain.shape != (1,) or not 0.8 <= gain[0] <= 2.4:
        raise ValueError("Invalid reserve gain")
    return float(gain[0])


def response_gain(setting, measured):
    if isinstance(setting, tuple):
        base, slope = setting
        return min(2.4, max(0.8, base + slope * measured / 3.55))
    return setting


def eligible(reserve, speed, target, line):
    """Leave braking, low targets and ordinary cruise untouched."""
    return (
        reserve in (0.25, 0.5)
        and line is None
        and target >= 5
        and 0 <= speed < target
        and min(3.55, 2.4 * (target - speed)) - 1.2 * (target - speed) > 0.08
    )
