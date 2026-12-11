"""Keep downstream crossing-time observations separate from on-board model features."""
import json
from pathlib import Path
import numpy as np

MILESTONES=(100,250,400,550)


def first_at(deltas,markers=MILESTONES):
    if len(deltas)!=600 or not np.isfinite(deltas).all():raise ValueError("Exactly two minutes of native positions are required")
    return dict(markers=list(markers),firstAt=[next((.2*(j+1) for j,d in enumerate(deltas) if d>=mark),None) for mark in markers])


def seconds(clock):
    a,b=clock["stay"],clock["shift"]
    ds=a["markers"]
    if ds!=b["markers"] or ds!=sorted(set(ds)) or len(ds)!=len(a["firstAt"]) or len(ds)!=len(b["firstAt"]):raise ValueError("Unmatched spatial clocks")
    def valid(values):
        known=[x for x in values if x is not None]
        return values==known+[None]*(len(values)-len(known)) and known==sorted(known) and all(0<x<=120.000001 for x in known)
    if not valid(a["firstAt"]) or not valid(b["firstAt"]):raise ValueError("Impossible route-crossing chronology")
    # A timeout provides a lower bound, never an invented arrival time. Early gains which
    # disappear before the next junction carry less weight than the latest observed times.
    obs=[(120. if x is None else x)-(120. if y is None else y) for x,y in zip(a["firstAt"],b["firstAt"]) if x is not None or y is not None]
    if not obs:return None
    return float(obs[-1] if len(obs)==1 else .7*obs[-1]+.3*obs[-2])


def from_logs(folder,case):
    out={};start=case["input"]["frame"];side=next(iter(case["target"]["arms"]))
    for tag in ("reference","alternative"):
        with (folder/(tag+".jsonl")).open() as f:
            xs=[];action=None
            for j,line in enumerate(f):
                q=json.loads(line)
                if q["frame"]!=start+(j+1)*12 or any(q["incidents"]):raise ValueError("Unsafe native timeline")
                if not j:action=q["action"]
                xs.append(q["progressM"])
        k="stay" if action=="proceed" else "shift" if action==side else None
        if not k or k in out:raise ValueError("Unexpected native entry")
        c=case["target"]["arms"][side]["keep" if k=="stay" else "shift"]
        if len(xs)!=600 or abs(c["mid"]-xs[299])>1e-6 or abs(c["end"]-xs[599])>1e-6:raise ValueError("Different end progress")
        out[k]=first_at(xs)
    return out


def from_departure(source,fork,case):
    i=case["input"];fr=i["frame"];side=next(iter(case["target"]["arms"]));out={};origin=None
    for path in (source.with_suffix(".jsonl"),fork/"stay.jsonl"):
        xs=[];choice=None
        with path.open() as f:
            for line in f:
                r=json.loads(line);frame=r["observationFrame"]
                if frame==fr-12:origin=r["operator"]["remainingM"]
                if frame<fr:continue
                if frame>=fr+7200:break
                if frame!=fr+len(xs)*12 or origin is None:raise ValueError("Incomplete physical source")
                if not xs:choice=r["decisionInterval"]["maneuver"]
                xs.append(origin-r["operator"]["remainingM"])
        k="stay" if choice=="proceed" else "shift" if choice==side else None
        if not k or k in out or len(xs)!=600:raise ValueError("Different two-minute native choices")
        v=case["target"]["arms"][side]["keep" if k=="stay" else "shift"]
        if abs(v["mid"]-xs[299])>1e-6 or abs(v["end"]-xs[599])>1e-6:raise ValueError("Changed physical arm")
        out[k]=first_at(xs)
    return out
