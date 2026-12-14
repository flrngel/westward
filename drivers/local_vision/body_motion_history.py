"""Track the center of a multi-camera vehicle silhouette in a wheel- and gyro-stabilized frame."""
import math
import numpy as np

def fit_track(points,actor):
    b=actor["footprint"];axis=b.get("axisDeg")
    if (len(points)<4 or axis is None or b.get("cameraCount",0)<2 or (b.get("boxIoU") or 0)<.62 or actor["ageS"]>.03
        or actor["kind"] not in ("car","truck","bus") or actor.get("cycleAmbiguous") or actor.get("motionQuarterSeconds") or actor.get("unimpededForecast") or not actor["forecast"]):return
    p=np.asarray(points);t=p[:,0]-p[-1,0];x=p[:,1:];den=t@t
    if -t[0]<.5 or den<.25:return
    slopes=[(x[j]-x[i])/(t[j]-t[i]) for i in range(len(t)) for j in range(i+2,len(t)) if t[j]-t[i]>=.38]
    if not slopes:return
    vel=np.median(slopes,axis=0);res=float(np.max(np.linalg.norm(x-(x[-1]+t[:,None]*vel),axis=1)))
    original=np.array(actor["forecast"][0])-actor["at"];ang=math.radians(axis);direction=np.array([math.sin(ang),math.cos(ang)])
    projection=lambda v:float(v@direction)*direction
    if np.linalg.norm(vel)>32 or res>1.75 or abs(x[-1,0])>12 or not -8<x[-1,1]<45:return
    vectors=np.stack([original,vel,projection(original),projection(vel)])
    normal=np.array([direction[1],-direction[0]])
    return vectors,dict(crossOriginal=abs(float(original@normal)),crossHistory=abs(float(vel@normal)),res=res,bearing=abs(direction[0]),iou=b["boxIoU"],views=b["cameraCount"],depth=x[-1,1],speed=float(np.linalg.norm(original)),disagree=float(np.linalg.norm(vel-original)))
class History:
    def __init__(self):
        self.t=None;self.v=None;self.y=None;self.p={}
    def update(self,now,v,actors):
        s=v["wheelSpeedMps"];w=math.radians(v["yawRateDegS"]);dt=now-self.t if self.t is not None else 0
        if not .15<dt<.26:self.p={}
        else:
            h=dt*(w+self.y)/2;d=dt*(s+self.v)/2;dx,dz=d*math.sin(h/2),d*math.cos(h/2);co,si=math.cos(h),math.sin(h)
            for track in self.p.values():
                for point in track:
                    x,z=point[1]-dx,point[2]-dz;point[1],point[2]=co*x-si*z,si*x+co*z
        self.t,self.v,self.y=now,s,w;keep={};out={}
        for a in actors:
            b=a["footprint"];k=a["id"]
            if a["ageS"]>.04 or b.get("cameraCount",0)<1 or (b.get("boxIoU")or 0)<.55 or not b.get("center"):continue
            q=self.p.get(k,[])
            if q and math.hypot(q[-1][1]-b["center"][0],q[-1][2]-b["center"][1])>7:q=[]
            q=(q+[[now,*b["center"]]])[-7:];keep[k]=q
            m=fit_track(q,a)
            if m is not None:out[k]=m
        self.p=keep;return out
