"""Causal features of three traffic strips in the current ego frame, from real visual tracks."""
import math
from collections import deque
import numpy as np

H=(0.,.8,1.6)
LATERAL=(-3.2,0.,3.2)


def geometry(a,t):
    sh=a["footprint"];x,z=sh["center"];ax,az=a["at"];ff=a["forecast"]
    if ff and t:
        times=[0.,*range(1,len(ff)+1)]
        x+=np.interp(t,times,[0.,*[xx-ax for xx,zz in ff]])
        z+=np.interp(t,times,[0.,*[zz-az for xx,zz in ff]])
    hd=sh["axisDeg"];ang=math.radians(hd or 0.)
    c,s=abs(math.cos(ang)),abs(math.sin(ang))
    # At unknown orientation the footprint's circumscribed disc retains both dimensions.
    w,l=((sh["widthM"]*c+sh["lengthM"]*s)*.5,(sh["lengthM"]*c+sh["widthM"]*s)*.5) if hd is not None else (math.hypot(sh["widthM"],sh["lengthM"])*.5,)*2
    return x,z,w,l


def optical_row(vehicle,vision,actors,lateral):
    speed=vehicle["wheelSpeedMps"];closing=vision["closingMps"];g=vision["frontGapM"]
    m=vision.get("mainLead") or {};wide=vision.get("wideLead") or {}
    sources=vision["rangeSources"];lead=max(0,speed-closing) if closing is not None else 0.
    cues=[float(sources.get(k,40.)) for k in ("frontMain","frontWide","rearBrakeLamps","trackedRearPanel","rearLampHousings")]
    near=[36.,36.,36.];counts=[0,0,0];left=[40.,40.,40.];lost=[0.,0.,0.];first=None
    for a in actors:
        for j,t in enumerate(H):
            x,z,w,l=geometry(a,t)
            if z+l<=2.33 or z-l>40:continue
            gap=max(0.,z-l-2.33)
            if abs(x-lateral)>1.08+w:
                if gap<14:left[j]=min(left[j],abs(x-lateral)-1.08-w)
                continue
            counts[j]+=1;lost[j]+=float(a["ageS"]>.21)
            if gap<near[j]:
                near[j]=gap
                if j==0:first=a
    ev=(first or {}).get("trackEvidence") or {};motion=ev.get("motionMps") or [0.,0.]
    body=(first or {}).get("footprint") or {}
    fx,fz=body.get("center",[0.,38.33]);hd=body.get("axisDeg")
    object_cues=[bool(first),len((first or {}).get("views",[])),(first or {}).get("ageS",8.),
        (first or {}).get("confidence",0.),body.get("widthM",0.),body.get("lengthM",0.),
        min(50.,abs(fx-lateral)),min(45.,fz),float(hd is not None),math.sin(2*math.radians(hd or 0.)),math.cos(2*math.radians(hd or 0.)),
        motion[0],motion[1],ev.get("geometryWeight") or 0.,ev.get("weight") or 0.,
        min(10.,ev.get("observedForS") or 0.),min(40.,ev.get("exposures") or 0.),(first or {}).get("cycleAmbiguous") or False,
        (first or {}).get("kind") in ("pedestrian","bicycle","motorcycle")]
    wheel=[speed,vehicle["yawRateDegS"],vehicle["pitchDeg"],vehicle["longitudinalAccelMps2"],vehicle["rackDeg"],vehicle["brake"]]
    base=np.array([min(36,(g if g is not None else 36.)+lead*t) for t in H]) if lateral==0. else np.array(near)
    features=[lateral,*wheel, min(40,g if g is not None else 40.),closing or 0.,lead,g is not None,vision["rangeObserved"],
        bool(vision.get("provisionalRange")),bool(vision.get("openingTrace")),bool(vision.get("rearBrakeFaces")),
        min(40,m.get("monocularGapM",40.)),min(40,wide.get("monocularGapM",40.)),m.get("confidence",0.),wide.get("confidence",0.),
        *cues,*near,*counts,*left,*lost,*object_cues,*base]
    return np.asarray(features,"f8"),base,near[0],(first or {}).get("id")


class TrackHistory:
    def __init__(self):
        self.samples=deque(maxlen=5)

    def update(self,now,vehicle,vision,actors):
        h=self.samples
        if h and abs(now-h[-1][0]-.2)>.012:h.clear()
        cur=[optical_row(vehicle,vision,actors,lat) for lat in LATERAL]
        h.append((now,cur)); result=[]
        if len(h)<5:return None
        for i,(x,b,g,id0) in enumerate(cur):
            prev=h[0][1][i];half=h[2][1][i]
            def history(v,t):
                a=v[0];common=id0 is not None and id0==v[3]
                # Raw range, reconstructed body and three camera range estimates can disagree independently.
                return [float(common),(g-v[2])/t,x[7]-a[7],x[9]-a[9],
                        x[14]-a[14],x[15]-a[15],x[18]-a[18],x[19]-a[19]]
            result.append((np.r_[x,history(prev,.8),history(half,.4)],b))
        return result
