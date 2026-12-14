"""Portable temporal sensor state for resuming an interrupted recorder."""

import base64
import hashlib
import json
import math
from collections import deque
from pathlib import Path

import numpy as np

# Everything else is either immutable calibration/model state or an output
# recomputed on the next exposure. There are no world actors or simulator poses.
FIELDS = {
    "": ("time", "started", "last_near", "recent_ranges", "provisional_range"),
    "route": ("x", "z", "heading", "side", "station", "map_dx", "map_dz"),
    "vision": ("lane", "ground", "time"),
    "local_map": ("keyframes",),
    "surround": ("tracks", "riders", "next_id", "recent_hazard", "covered_side"),
    "surround.traffic_trails": ("history",),
    "signals": (),
    "lead": (),
    "lead_history": (),
    "gap_trace": (),
    "brake_observations": ("history", "readings"),
    "rear_face": (),
}


def component(harness, name):
    for key in name.split(".") if name else ():
        harness = getattr(harness, key)
    return harness


def encode(x):
    if isinstance(x, np.ndarray) or isinstance(x, np.generic):
        a = np.asarray(x)
        if a.dtype.kind not in "bifu":
            raise TypeError(f"Unsupported sensor array {a.dtype}")
        return [
            "array",
            a.dtype.str,
            list(a.shape),
            base64.b64encode(a.tobytes()).decode("ascii"),
        ]
    if isinstance(x, dict):
        return ["map", [[encode(k), encode(v)] for k, v in x.items()]]
    if isinstance(x, deque):
        return ["deque", x.maxlen, [encode(item) for item in x]]
    if isinstance(x, (list, tuple, set)):
        return [type(x).__name__, [encode(item) for item in x]]
    if type(x) is float and not math.isfinite(x):
        if math.isnan(x):
            raise ValueError("Unexpected NaN in sensor history")
        return ["infinity", 1 if x > 0 else -1]
    if x is None or type(x) in (float, str, bool, int):
        return x
    raise TypeError(f"Unsupported sensor history type {type(x).__qualname__}")


def decode(x):
    if not isinstance(x, list):
        return x
    kind = x[0]
    if kind == "array":
        dtype = np.dtype(x[1])
        if dtype.kind not in "bifu":
            raise ValueError("Unsupported sensor element type")
        a = (
            np.frombuffer(base64.b64decode(x[3], validate=True), dtype=dtype)
            .reshape(x[2])
            .copy()
        )
        return a[()] if a.ndim == 0 else a
    if kind == "map":
        return {decode(k): decode(v) for k, v in x[1]}
    if kind == "deque":
        return deque((decode(item) for item in x[2]), maxlen=x[1])
    if kind == "infinity":
        return math.inf if x[1] == 1 else -math.inf
    return {"tuple": tuple, "list": list, "set": set}[kind](
        decode(item) for item in x[1]
    )


def runtime_version():
    return json.loads(
        (Path(__file__).resolve().parents[2] / "package.json").read_text()
    )["version"]


def save(path, harness, frame, revision, image_hash):
    data = {}
    for name, fields in FIELDS.items():
        obj = component(harness, name)
        data[name] = {k: encode(getattr(obj, k)) for k in fields or vars(obj)}
    value = dict(
        schema=1,
        simulatorVersion=runtime_version(),
        frame=frame,
        revision=revision,
        imageSHA256=image_hash,
        components=data,
    )
    payload = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(hashlib.sha256(payload).hexdigest().encode() + b"\n" + payload)
    tmp.replace(path)


def load(path, revision):
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("Invalid sensor checkpoint size")
    expected, data = path.read_bytes().split(b"\n", 1)
    if hashlib.sha256(data).hexdigest().encode() != expected:
        raise ValueError("Damaged sensor checkpoint")
    obj = json.loads(data)
    if (
        obj["schema"] != 1
        or obj.get("simulatorVersion") != runtime_version()
        or obj["revision"] != revision
        or set(obj["components"]) != set(FIELDS)
    ):
        raise ValueError("Wrong sensor checkpoint")
    return obj


def install(harness, checkpoint):
    for name, fields in FIELDS.items():
        obj = component(harness, name)
        values = checkpoint["components"][name]
        if set(values) != set(fields or vars(obj)):
            raise ValueError(f"Wrong sensor fields for {name}")
        for k, v in values.items():
            setattr(obj, k, decode(v))
