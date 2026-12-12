"""Response of a checked D1 through trajectory when tracking traffic in front."""

import hashlib

from safetensors import safe_open

FILE = "trailing-response.safetensors"
SCHEMA = "westward-trailing-response-v1"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return None
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["gain"]:
            raise ValueError("Incompatible trailing response checkpoint")
        gain = f.get_tensor("gain")
    if gain.shape not in ((1,), (2,)) or not 0.8 <= gain[0] <= 2.4:
        raise ValueError("Invalid trailing response gain")
    if gain.shape == (1,):
        return float(gain[0])
    if not 0 <= gain[1] <= 1.6:
        raise ValueError("Invalid trailing response slope")
    return tuple(map(float, gain))


def eligible(packet, target, line, occupied):
    speed = packet["vehicle"]["wheelSpeedMps"]
    # Never reduce braking, change the speed limit or delay acceleration on
    # open road. Leave turns and controlled approaches on their original law.
    return (
        not occupied
        and line is None
        and packet["vision"]["frontGapM"] is not None
        and target >= 5
        and 0 <= speed < target
        and min(3.55, 2.4 * (target - speed)) - 1.2 * (target - speed) > 0.08
    )
