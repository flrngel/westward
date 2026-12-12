"""Selective D1 pass preference learned from paired physical arrival clocks."""
import hashlib
import math
import numpy as np
from safetensors import safe_open

from .passing_cost import features, THROUGH

FILE = "native-pass-margin.safetensors"
SCHEMA = "westward-d1-selective-pass-v1"


def load(path, parent):
    if not path.exists():
        return None
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}:
            raise ValueError("Different D1 parent for pass preference")
        data = {k: f.get_tensor(k) for k in f.keys()}
    if (data["cutoff"].shape != (1,) or not 0 < data["cutoff"][0] <= 1 or
            data["beta"].shape not in ((4,), (12,), (14,)) or data["mean"].ndim != 1 or
            data["projection"].shape != (len(data["mean"]), 2) or
            not all(np.isfinite(v).all() for v in data.values())):
        raise ValueError("Invalid selective pass parameters")
    if "signalCost" in data:
        cost = data["signalCost"]
        if cost.shape != (1,) or not -1.8 <= cost[0] <= 0:
            raise ValueError("Invalid signal pass cost")
    if "flow" in data:
        w = data["flow"]
        if "advance" in data or w.shape != (4,) or np.any(w[1:] < 0):
            raise ValueError("Invalid moving pass residual")
    if "advance" in data:
        w = data["advance"]
        if w.shape != (4,) or np.any(w[1:3]<0) or not .25 <= w[3] <= 1.:
            raise ValueError("Invalid advance margin")
    if "taper" in data:
        v = data["taper"]
        if v.shape != (3,) or not 0 < v[0] <= v[1] <= 120 or not -1.8 <= v[2] < 0:
            raise ValueError("Invalid taper regret")
    if "fallback" in data:
        v = data["fallback"]
        if v.shape != (3,) or not 0 < v[0] <= v[1] <= 120 or not -1.8 <= v[2] < 0:
            raise ValueError("Invalid unmarked taper correction")
    return data


def inputs(names, p, s, n, g, h, context):
    stay = max((k for k in THROUGH if k in names), key=lambda k: p[names.index(k)])
    a, b = names.index(stay), names.index(n)
    y = np.log(max(1e-8, p[b])/max(1e-8, p[a]))
    x = features(s, n, g)
    geom = s["feasiblePaths"]
    advantage = geom[n]["inThreeSecondsM"][1]-geom[stay]["inThreeSecondsM"][1]
    pace = geom[n]["targetMph"]-geom[stay]["targetMph"]
    activation = (h/max(1e-9,np.linalg.norm(h))-context["mean"]) @ context["projection"]
    rear = float(geom[n].get("fasterTrafficApproachingFromBehind", False))
    f = np.r_[1., x[1], x[2]-1., x[3]-1., x[4]-.5, x[5]-.5, x[6], x[8], rear,
              np.clip(advantage/8.,-2,2), np.clip(pace/8.,-2,2), np.clip(y,-2,2),
              np.clip(activation,-2,2)]
    return f, a, b, y


def predict(names, hidden, state, p, geometry, model):
    n = names[int(np.argmax(p))]
    if geometry.get("change_right", {}).get("unmarkedTaper"):
        # No extra encouragement of the adjacent lane when the lead is
        # uncertain. Redistribute only the two relevant D1 probabilities.
        if (n!="change_right" or "fallback" not in model or "change_left" in names
                or state["road"].get("merging") or not geometry[n]["endsNearSignal"]
                or state["road"]["signalForOurApproach"] in ("red","amber")
                or state["feasiblePaths"][n].get("overtake")):
            return p
        candidates=[names.index(k) for k in THROUGH if k in names]
        low,high,shift=model["fallback"]
        if not candidates or not low<=geometry[n]["travelSeconds"]<=high:
            return p
        a,b=max(candidates,key=lambda i:p[i]),names.index(n)
        odds=p[b]/max(1e-12,p[a])*math.exp(shift)
        out=np.array(p,dtype=float)
        out[a]=(p[a]+p[b])/(1+odds)
        out[b]=p[a]+p[b]-out[a]
        return out if np.argmax(out)==a else p
    if ("taper" in model and n == "change_right" and set(names) == {"yield", "creep", n}
            and geometry.get(n, {}).get("endsNearSignal")
            and not state["road"].get("merging") and state["road"]["signalForOurApproach"] not in ("red", "amber")
            and state["feasiblePaths"][n].get("overtake")):
        lo, hi, correction = model["taper"]
        if lo <= geometry[n]["travelSeconds"] <= hi:
            a, b = names.index("creep"), names.index(n)
            odds = p[b] / max(p[a], 1e-12) * math.exp(correction)
            out = np.array(p, dtype=float)
            out[a] = (p[a] + p[b]) / (1 + odds)
            out[b] = p[a] + p[b] - out[a]
            return out if np.argmax(out) == a else p
    if "flow" in model and n in THROUGH:
        from .pass_flow import adjust
        return adjust(names, p, state, geometry, model["flow"])
    if "advance" in model and n in THROUGH:
        from .parallel_lane import adjust
        return adjust(names,p,state,geometry,model["advance"])
    if (n not in geometry or not any(k in names for k in THROUGH)
            or sum(k.startswith("change_") for k in names) != 1
            or state["road"].get("merging") or state["road"]["signalForOurApproach"] in ("red","amber")
            or not state["feasiblePaths"][n].get("overtake")):
        return p
    x, a, b, z = inputs(names, p, state, n, geometry[n], np.asarray(hidden, dtype=float), model)
    beta = model["beta"]
    cost = x[:len(beta)] @ beta
    if "signalCost" in model and n == "change_right" and geometry[n]["endsNearSignal"]:
        cost += model["signalCost"][0]
    adjusted = z + np.clip(cost, -1.8, 1.8)
    if adjusted > -model["cutoff"][0]:
        return p
    out = np.array(p, dtype=float)
    mass = p[a] + p[b]
    out[b] = mass / (1 + math.exp(-adjusted))
    out[a] = mass - out[b]
    return out if np.argmax(out) == a else p
