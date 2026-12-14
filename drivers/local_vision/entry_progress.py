"""Conditional D1 probability of passing a slower leader before the passing lane ends."""
import math
import numpy as np
from .lane_decisions import SHIFTS,THROUGH
from .route_lane_policy import geometry

SCHEMA='westward-native-entry-progress-v1'

def pair(names,state,prior):
    ps=state['feasiblePaths'];old=names[int(np.argmax(prior))]
    passes=[n for n in names if n in SHIFTS and ps[n].get('passingLane')]
    straight=[n for n in names if n in THROUGH];t=max(straight,key=lambda n:prior[names.index(n)]) if straight else None
    if len(passes)!=1 or not t or old not in (t,passes[0]) or state['road'].get('merging'):return None
    return t,passes[0]

def features(names,h,s,p,m):
    t,k=pair(names,s,p);dest=s['feasiblePaths'][k];lane=dest['passingLane'];speed=max(0.,s['vehicle']['wheelSpeedMps']);cap=s['navigation']['limitMph']*.44704
    pair_=dest.get('observedTraffic') or dict(current=geometry(s,0.),adjacent=geometry(s,3.2 if k=='change_right' else -3.2))
    def traffic(a):
        gap=a['nearestClearanceM'];v=a['nearestPaceMps'];return min(65.,max(0.,gap if gap is not None else 65.)),min(cap,max(0.,v if v is not None else cap))
    g,v=traffic(pair_['current']);g2,v2=traffic(pair_['adjacent'])
    when=min(75.,lane['travelSeconds']);tstop=s['road'].get('stopLineAheadM');room=min(650.,lane['availableM'])
    # Use a signed expected distance advantage and retain the opportunity cost of merging back.
    f=np.r_[when,room,lane['endsNearSignal'],lane['atLeast'],speed,cap-speed,
            g,g2-g,v,v2-v,min(100.,when*max(0.,v2-v)),min(12.,g/max(1.,speed)),min(300.,tstop if tstop is not None else 300.),
            dest['inThreeSecondsM'][1]-s['feasiblePaths'][t]['inThreeSecondsM'][1],bool(dest.get('fasterTrafficApproachingFromBehind')),
            (np.asarray(h,dtype='f8')/max(1e-9,np.linalg.norm(h))-m['center'])@m['basis']]
    if "motionEvidence" in m:
        from .pass_motion_evidence import features as motion_features
        f=np.r_[f,motion_features(s,k)]
    base=math.log(max(1e-8,p[names.index(k)])/max(1e-8,p[names.index(t)]))
    return f,base

def predict(names,h,s,p,m):
    ab=pair(names,s,p)
    if ab is None:return p
    x,z=features(names,h,s,p,m);w=m['entryProgress'];z+=float(w[0]+np.clip((x-m['mean'])/m['scale'],-3.,3.)@w[1:])
    if abs(z)<.16:return p
    i,j=map(names.index,ab);v=1/(1+np.exp(-np.clip(z,-20,20)));out=np.asarray(p,dtype='f8').copy();both=out[i]+out[j];out[i]=both*(1-v);out[j]=both*v
    return out if int(np.argmax(out)) in (i,j) else p

def validate(m):
    if (m['entryProgress'].shape!=(len(m['mean'])+1,) or m['mean'].shape!=m['scale'].shape or len(m['mean'])!=15+m['basis'].shape[1]+(13 if 'motionEvidence' in m else 0) or
        m['basis'].shape[0]!=len(m['center']) or np.any(m['scale']<=0) or any(not np.all(np.isfinite(x)) for x in m.values())):raise ValueError('Invalid native entry model')
