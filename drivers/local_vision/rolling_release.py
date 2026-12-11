"""A bounded accelerator release for an already legal forward trajectory."""
import hashlib

import numpy as np
from safetensors import safe_open
from .rolling_pace import infer

FILE="rolling-release.safetensors"
SCHEMA="westward-rolling-release-v1"


def release(features,speed,target,estimate,cut,fraction):
    if (speed<4.5 or target<=speed+.25 or estimate>cut or not features[13] or features[15]
            or abs(features[4])>2.5):
        return target
    # Never ask for braking. Maintain at least the current wheel speed.
    return max(speed,round(target-fraction*min(target-speed,1.2),2))


def load(path,parent):
    if not path.exists():
        return
    with safe_open(path,framework="numpy") as f:
        if f.metadata()!=dict(schema=SCHEMA,base=hashlib.sha256(parent.read_bytes()).hexdigest()):
            raise ValueError("Different parent checkpoint")
        m={k:f.get_tensor(k)for k in f.keys()}
    if (m["policy"].shape!=(2,) or m["parameters"].shape!=(3,) or not 0<m["policy"][1]<=1
            or m["forest"].shape[1:]!=(5,) or not all(np.isfinite(v).all()for v in m.values())):
        raise ValueError("Invalid rolling release model")
    return m
