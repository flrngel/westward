"""Calibrate a short bumper range against the actual camera lane. No map location or clock."""
import hashlib
import math
import numpy as np
from safetensors import safe_open

FILE='corridor-motion.safetensors'
SCHEMA='westward-d1-corridor-motion-v1'

def load(path,parent):
    if not path.exists():return
    with safe_open(path,framework="numpy") as f:
        if f.metadata()!={"schema":SCHEMA,"base":hashlib.sha256(parent.read_bytes()).hexdigest()}:raise ValueError("Mismatched motion estimator")
        m={k:f.get_tensor(k)for k in f.keys()}
    if set(m)!={'trees','offset','parameters'} or not all(np.isfinite(z).all()for z in m.values()) or m['trees'].shape[1:]!=(5,) or m['parameters'].shape!=(3,):raise ValueError('Invalid motion estimator')
    return m

def score(m,x):
    values=np.asarray(x,dtype=np.float32);base,rate,_=m['parameters']
    for start in m['offset']:
        j=int(start)
        while True:
            left,right,col,t,leaf=m['trees'][j]
            if left<0:
                base+=rate*leaf
                break
            j=int(start+(left if values[int(col)]<=t else right))
    return float(1/(1+math.exp(-max(-50.,min(50.,base)))))

def features(o,s):
    bus=o['vehicle'];v=bus['wheelSpeedMps'];vis=o['vision'];nav=o['routeEstimate']
    g=vis['frontGapM'];m=vis['mainLead'];w=vis['wideLead'];src=vis['rangeSources']
    if g is None or not (4.<g<29. and 2.<v<18.):return
    lane=s['plans'][1]['path']
    if len(lane)<4 or any(t[1]>=u[1] for t,u in zip(lane,lane[1:])):return
    zs=[p[1]for p in lane];xs=[p[0]for p in lane]
    def center(z):return float(np.interp(z,zs,xs))
    def motor(det):
        if not det:return [-1.]*10
        z=det['gapM'];x=det['rightM'];box=det['imageBox']
        return [z-g,abs(x),abs(x-center(z+2.33)),det.get('monocularGapM',z)-g,det['confidence'],box[2],box[3],float('trackId'in det),float(det['clippedSide']),float(det['kind'] in ('car','truck','bus'))]
    x=[v,g,vis['closingMps'] or 0.,v-(vis['closingMps']or 0.),bus['longitudinalAccelMps2'],abs(bus['yawRateDegS']),abs(bus['rackDeg']),bus['pitchDeg'],
       abs(center(g)),abs(center(min(28,g+6))-center(g)),abs(center(13)),abs(center(25)),nav['curveSpeedMph']*.44704,
       int(vis['rangeObserved']),int(vis['rangeAcquired']),int(vis['provisionalRange']),int(vis['openingTrace']),int(bool(vis['rearBrakeFaces'])),
       int(vis['occludedGapM']is not None),int('trackedRearPanel'in src),int('rearLampHousings'in src),*motor(m),*motor(w)]
    near=[];front=40.;closest=40.;blind=40.;foot=40.;intruding=40.
    for a in s['actors']:
        b=a['footprint'];cx,cz=b['center'];axis=b.get('axisDeg')
        if cz<1 or cz>38 or abs(cx)>13:continue
        angle=math.radians(axis or 0);slope=math.atan(.5*(center(cz+1)-center(cz-1)))
        sn=abs(math.sin(angle-slope));co=abs(math.cos(angle-slope))
        lat=abs(cx-center(cz))*math.cos(slope)-.99-.5*(co*b['widthM']+sn*b['lengthM'])
        z=cz-2.33-.5*(co*b['lengthM']+sn*b['widthM'])
        if a['relation']=='ahead in lane':front=min(front,z)
        if lat<.60:closest=min(closest,z)
        if lat<.15:foot=min(foot,z)
        if lat<1.8 and a['kind'] not in ('car','truck','bus'):blind=min(blind,z)
        if a['relation'] in ('crossing path','in crosswalk')or a['relation'].startswith('blocking'):intruding=min(intruding,z)
        near.append((abs(z-g)+max(0.,lat-.2),lat,z-g,sn,abs(cx),a['confidence'],a['ageS'],float(b.get('boxIoU')or 0),len(a['views']),float(a['relation']=='ahead in lane')))
    x.extend((front-g,closest-g,foot-g,blind-g,intruding-g))
    x.extend(min(near) if near else [40.]*10)
    return np.asarray(x,dtype=float)

def eligible(o,s):
    b=o['vehicle'];vis=o['vision'];q=s['plans'][1];g=vis['frontGapM'];v=b['wheelSpeedMps']
    if not (g and 2<v<18 and 4<g<29 and q['name']=='proceed' and q['allowed'] and q['indicator']=='off'
            and not q['conflict'] and q['targetMps']<v+.6 and s['stopPositionM']is None
            and not s['rule'] and not s['occludedSides'] and not s['crosswalk'] and not o['surround']['cornerHazard']
            and not vis['rearBrakeFaces'] and not vis['trackedRearPanel'] and not vis['rearLampHousings']
            and not ('turnApexAheadM'in q or 'laneEndAheadM'in s) and s['signal']['aspect']not in ('red','amber')
            and not any(a['kind']not in ('car','truck','bus')and abs(a['at'][0])<4 and -2<a['at'][1]<g+6 for a in s['actors'])):return False
    # Never use a longer model range to commit past the distance at which the
    # first observation could still be a stationary vehicle.
    return bool(g>2.7+.65*v+v*v/10.4 and o['routeEstimate']['curveSpeedMph']*.44704>v+.25)
