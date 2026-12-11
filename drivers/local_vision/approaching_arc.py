"""Predict an approaching motor vehicle's lane offset over a bend from the current sensor frame."""
import hashlib
import math
from safetensors import safe_open
import numpy as np
from .oncoming import reference

FILE = "approaching-arc.safetensors"
SCHEMA = "westward-oncoming-v1"


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as file:
        if file.metadata() != dict(schema=SCHEMA, base=hashlib.sha256(parent.read_bytes()).hexdigest()):
            raise ValueError("Different parent for oncoming motion estimate")
        w, pad = file.get_tensor("weights"), file.get_tensor("pad")
    if w.shape != (13, 2) or not np.isfinite(w).all() or pad.shape != (1,) or not .1 <= pad[0] <= .45:
        raise ValueError("Invalid oncoming motion weights")
    return w, float(pad[0])


def encode(x):
    return np.array([1.,x[2]+3.2,x[3],x[4]/10,(x[5]+13)/10,x[6]/5,x[7],(x[1]-18)/20,x[16],x[17],x[18]/5,x[19],x[20]/5])


def sample(a,lane,junction,speed):
    b=a['footprint'];axis=b.get('axisDeg');x,z=b['center']
    if (junction or not 7<z<41 or not a['forecast'] or a.get('motionQuarterSeconds')
            or a.get('unimpededForecast') or a.get('cycleAmbiguous') or a['ageS']>.21
            or a['kind']not in ('car','truck','bus') or a['relation'].startswith('blocking')
            or axis is None or b.get('cameraCount',0)<2 or (b.get('boxIoU') or 0)<.65):return
    vx,vz=[q-t for q,t in zip(a['forecast'][0],a['at'])]
    if not -38<vz<-4 or abs(vx)>14:return
    pose=reference(lane,z)
    if not pose:return
    cx,slope=pose;heading=math.atan(slope)
    angle=math.radians((axis-math.degrees(heading)+90)%180-90)
    side=(x-cx)*math.cos(heading);drift=vx-vz*slope
    if not -7<side<-1.7 or abs(angle)>.53 or abs(slope)>.55:return
    t=min(2.8,z/max(1.,speed-vz));q=reference(lane,max(0.,z+t*vz));near=reference(lane,3.)
    if q is None or near is None:return
    offset=x+vx*t-q[0];width=.5*(b['widthM']*math.cos(angle)+b['lengthM']*abs(math.sin(angle)))
    return np.array([x,z,side,angle,vx,vz,drift,slope,b['widthM'],b['lengthM'],b['boxIoU'],
                     b.get('worstViewIoU')or 0,b['cameraCount'],a['confidence'],speed,t,
                     near[1]-slope,q[1]-slope,offset,abs(side)-width-1.,vx-math.tan(math.radians(axis))*vz,
                     float('front-narrow'in a['views']),a['at'][0]-x,a['at'][1]-z,float('wheelViews'in b)])

def arc(row,lane,delta,forward):
    # Start at the measured center, transport a bounded lateral residual along
    # the local lane and rotate the body continuously toward its tangent.
    x,z,side,angle,vx,vz,drift,slope=row[:8];motion=[]
    for i in range(1,13):
        t=i/4;dz=forward*t;pose=reference(lane,z+dz)
        if not pose:return
        center,s=pose;weight=min(1.,t/max(.65,row[15]));normal=math.sqrt(1+s*s)
        dx=center+(side+weight*delta)*normal-x
        turn=math.degrees(math.atan(s)-math.atan(slope)-angle*weight)
        motion.append([round(float(dx),3),round(float(dz),3),round(float(turn),2)])
    return motion


def predict(x, lane, weights):
    # Keep the unconstrained forecast for any near, encroaching or
    # substantially misaligned footprint, independently of the learned fit.
    if x[1] < 12 or x[19] < .45 or abs(x[3]) > .35:
        return
    lateral, pace = encode(x) @ weights
    dz = min(-2., x[5] + np.clip(pace, -7., 7.))
    return arc(x, lane, float(np.clip(lateral, -.9, .9)), dz)


def update(model, actors, lane, speed):
    weights, pad = model
    for actor in actors:
        evidence = sample(actor, lane, False, speed)
        motion = predict(evidence, lane, weights) if evidence is not None else None
        if not motion:
            continue
        actor["motionQuarterSeconds"] = motion
        actor["poseAllowanceM"] = actor.get("poseAllowanceM", 0.) + pad
        x, z = actor["at"]
        actor["forecast"] = [[round(x+dx, 2), round(z+dz, 2)] for dx,dz,_ in motion[3::4]]
        actor["forecastSource"] = "measured approach along bend"
