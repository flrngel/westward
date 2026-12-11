"""A fixed lower bound on leader motion supported by two consecutive camera exposures."""
import hashlib
import numpy as np
from safetensors import safe_open
from .queue_velocity import expand
FILE="queue-motion-consensus.safetensors"
SCHEMA="westward-queue-motion-consensus-v1"
def load(path,parent):
    if not path.exists():return
    with safe_open(path,framework="numpy")as f:
        if f.metadata()!={"schema":SCHEMA,"base":hashlib.sha256(parent.read_bytes()).hexdigest()}:raise ValueError("Mismatched queue-motion checkpoint")
        m={k:f.get_tensor(k)for k in f.keys()}
    if set(m)!={k+"."+n for k in ("reg","cls")for n in ("params","trees","starts")}|{"thresholds"}or not all(np.isfinite(v).all()for v in m.values()):raise ValueError("Incorrect queue-motion weights")
    return m
def values(m,raw):
    x=expand(raw).astype("f4")[0];out=[]
    for k in ("reg","cls"):
        base,rate=m[k+".params"];trees=m[k+".trees"]
        for off in m[k+".starts"]:
            i=int(off)
            while True:
                left,right,f,th,leaf=trees[i]
                if left<0:base+=rate*leaf;break
                i=int(off+(left if x[int(f)]<=th else right))
        out.append(float(base) if k=="reg" else float(1/(1+np.exp(-np.clip(base,-50,50)))))
    return out

class Evidence:
    def __init__(self):
        from .queue_velocity import Window
        self.window=Window()
        self.previous=None

    def observe(self,model,now,packet,scene):
        x=self.window.observe(now,packet,scene)
        prev=self.previous
        self.previous=None
        if x is None or not (0<=x[0]<=1.8 and 2.7<x[2]<5 and x[3]<=1.25 and not x[13]):return False
        speed,prob=values(model,x);margin,cut=model["thresholds"]
        if speed-margin<1.30 or prob<cut:return False
        self.previous=self.window.last
        return prev is not None and prev[1]==self.previous[1] and abs(now-prev[0]-.2)<.015

    def state(self):
        return dict(previous=self.previous,last=self.window.last,history=[x.tolist() for x in self.window.history])

    def restore(self,state):
        self.previous=state.get("previous")
        self.window.last=state.get("last")
        self.window.history=[np.asarray(x) for x in state.get("history",[])]

def checked_floor(packet,scene):
    s=scene["signal"];line=s.get("stopLineM");turn=packet["routeEstimate"].get("nextTurn")
    return (not (scene["rule"] or scene["conflicts"] or scene["crosswalk"] or scene["occludedSides"]
            or packet["surround"]["cornerHazard"] or scene["stopPositionM"] is not None
            or s["aspect"] in ("red","amber") or (s["aspect"]!="green" and line is not None and line<65)
            or (turn and turn["distanceM"]<40) or scene["location"]!="road segment"))
