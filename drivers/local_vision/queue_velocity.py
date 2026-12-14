"""Observe and conservatively estimate a close queue leader's measured motion across two windshields."""
import numpy as np
def expand(raw):
    # A receding body shrinks in the image. Stabilize the angular rate by its current apparent size.
    a=np.atleast_2d(np.array(raw,dtype=float));n=a[:,:16];parts=[n[:,[0,1,2,3,4,12,13,14,15]]]
    for start in (16,32):
        rate=a[:,start:start+16];v=n[:,0,None]
        optical=v-rate[:,5:9]*np.maximum(2.,n[:,4,None]-1)/np.maximum(1.,n[:,5:9])
        velocity=v+rate[:,[2,4,9,10,11,12]]
        parts.extend((np.clip(optical,-9,12),np.clip(velocity,-9,12),np.clip(np.max(optical,axis=1)-np.min(optical,axis=1),0,10)[:,None]))
    return np.column_stack(parts)

class Window:
    def __init__(self):self.last=None;self.history=[]
    def observe(self,now,o,scene):
        v=o["vehicle"];vis=o["vision"];m=vis["mainLead"];w=vis["wideLead"];g=vis["frontGapM"]
        if (not 0<=v["wheelSpeedMps"]<3.5 or g is None or not 1.3<g<9 or not m or not w or not m["inPath"] or not w["inPath"] or m["clippedSide"] or w["clippedSide"] or m.get("trackId")is None or m.get("trackId")!=w.get("trackId")):
            self.last=None;self.history=[];return
        t=next((a for a in scene["actors"] if a["id"]==m["trackId"] and a["kind"]in ("car","truck","bus")and not a.get("cycleAmbiguous")),None)
        if t is None:self.last=None;self.history=[];return
        import math
        b=t["footprint"];x,z=b["center"];axis=b.get("axisDeg")
        if (b.get("cameraCount",0)<2 or (b.get("boxIoU")or 0)<.65 or axis is None or abs(math.sin(math.radians(axis)))>.35 or abs(x)>1.2 or t["ageS"]>.03 or not t["forecast"]):
            self.last=None;self.history=[];return
        if self.last is None or abs(now-self.last[0]-.2)>.015 or self.last[1]!=t["id"]:self.history=[]
        src=vis["rangeSources"];base=max(0.,v["wheelSpeedMps"]-(vis["closingMps"]or 0));self.last=(now,t["id"])
        cur=np.asarray([v["wheelSpeedMps"],v["yawRateDegS"]/10,g,base,z,m["imageBox"][2],m["imageBox"][3],w["imageBox"][2],w["imageBox"][3],m["gapM"],w["gapM"],m.get("monocularGapM")or 0,w.get("monocularGapM")or 0,float(bool(vis["rearBrakeFaces"])),src.get("trackedRearPanel")or 0,src.get("rearLampHousings")or 0])
        self.history=(self.history+[cur])[-4:]
        if len(self.history)==4:return np.r_[cur,(cur-self.history[0])/.6,(cur-self.history[-2])/.2]
FILE="rolling-queue-floor.safetensors"
SCHEMA="westward-rolling-queue-v1"
def load(path,parent):
    import hashlib
    from safetensors import safe_open
    if not path.exists():return
    with safe_open(path,framework="numpy")as f:
        if f.metadata()!={"schema":SCHEMA,"base":hashlib.sha256(parent.read_bytes()).hexdigest()}:raise ValueError("Different rolling-queue parent")
        m={k:f.get_tensor(k)for k in f.keys()}
    if set(m)!={"trees","starts","params"} or m["trees"].ndim!=2 or m["trees"].shape[1]!=5 or m["params"].shape!=(3,) or not all(np.isfinite(v).all() for v in m.values()):raise ValueError("Corrupt queue head")
    return m
def probability(m,raw):
    base,rate,_=m["params"];x=expand(raw).astype("f4")[0]
    for off in m["starts"]:
        i=int(off)
        while True:
            l,r,f,t,leaf=m["trees"][i]
            if l<0:base+=rate*leaf;break
            i=int(off+(l if x[int(f)]<=t else r))
    return float(1/(1+np.exp(-np.clip(base,-50,50))))
def moving(m,x):
    return bool(x is not None and x[0]<=1.8 and 2.7<x[2]<5 and x[3]<=1.25 and not x[13] and probability(m,x)>=m["params"][2])
