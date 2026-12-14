"""Use two rear-camera views of a lane marking to place an observed following vehicle."""
import math
import numpy as np

def separated(actor, lane, markings, old_side, ego_speed):
    b=actor["footprint"];x,z=b["center"];axis=b.get("axisDeg");side=old_side
    if (side not in (-1,1) or actor["ageS"]>.03 or actor["kind"] not in ("car","truck","bus") or actor.get("cycleAmbiguous") or actor.get("motionQuarterSeconds") or not actor["forecast"] or not -17<z<-5
        or b.get("cameraCount",0)<2 or (b.get("boxIoU")or 0)<.73 or axis is None or not any(k in actor["views"]for k in ("rear","left-repeater","right-repeater"))):return False
    lx,lz,le,ri,*_=lane[0];width=ri-le
    if not 2.6<=width<=4.2 or len(lane)<3:return False
    # Seek the stripe between source and receiver next to the receiver lane that the planner is already following.
    edge=ri if side>0 else le;sl=(lane[2][0]-lx)/(lane[2][1]-lz);target=edge-sl*lz
    if abs(sl)>.4:return False
    fits=[]
    for a in markings:
        if a.get("kind")!="white" or a.get("view")not in ("rear","left-repeater","right-repeater","left-pillar","right-pillar"):continue
        (x0,z0),(x1,z1)=sorted(a["points"],key=lambda p:p[1])
        if z0>-.6 or z1-z0<.9 or z0<-18 or z1>2:continue
        slope=(x1-x0)/(z1-z0);y=x0-slope*z0
        if abs(slope-sl)>.14 or abs(y-target)>.46:continue
        fits.append((a["view"],y,slope,z0,z1))
    if len({f[0] for f in fits})<2:return False
    # Two independent camera lines must agree where the *body* is, not just at the axle.
    estimates=[y+s*z for _,y,s,_,_ in fits]
    if max(estimates)-min(estimates)>.52 or min(f[3] for f in fits)>z+7.:return False
    vx,vz=np.subtract(actor["forecast"][0],actor["at"]);theta=math.radians(axis);ss,cs=math.sin(theta),math.cos(theta)
    front=z+.5*(abs(ss)*b["widthM"]+abs(cs)*b["lengthM"]);gap=-2.33-front
    # The following vehicle retains a full service stop behind our current rear bumper, even if we stay here.
    if gap < 2.7+.55*max(0,vz)+max(0,vz)**2/(2*3.4) or vz<-.6 or vz>ego_speed+3.5:return False
    for _,y,s,_,_ in fits:
        normal=math.sqrt(1+s*s);extent=(abs(cs+s*ss)*b["widthM"]+abs(ss-s*cs)*b["lengthM"])/2
        for t in (0.,1.,2.2):
            # Require the full oriented vehicle plus a growing observation margin outside each observed divider.
            if side*((x+vx*t)-y-s*(z+vz*t))-extent <= normal*(.20+.09*t):return False
    return True
