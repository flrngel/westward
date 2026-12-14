"""A D1 answer-slot readout for a blocked merge with two currently feasible options."""
import hashlib
import numpy as np
from safetensors import safe_open

FILE="merge-recovery.safetensors"
SCHEMA="westward-d1-merge-recovery-v1"


def applies(names,state):
    q=state['road'].get('merge') or {}
    return set(names)=={'abort_change','yield'} and q.get('holdPreservesRequest') and bool(q.get('intendedLaneBlockedBy'))


def features(names,h,state,prior,m):
    p=state['feasiblePaths'];r=state['road'];merge=r['merge'];temporal=state['temporal'];v=state['vehicle']
    a=prior[names.index('abort_change')];b=prior[names.index('yield')]
    z=(np.asarray(h)-m['center'])@m['basis']
    line=r.get('stopLineAheadM');gap=temporal.get('frontGapM');pocket=merge.get('originalLaneStopBoundaryM');why=merge['intendedLaneBlockedBy']
    return np.r_[z,np.log(max(1.e-7,a)/max(1.e-7,b)),v['wheelSpeedMps'],abs(v['rackDeg']),
        p['abort_change']['inThreeSecondsM'][1]-p['yield']['inThreeSecondsM'][1],p['abort_change']['targetMph'],
        p['abort_change']['inThreeSecondsM'][0],merge['originalLane']=='right',why=='vehicle in adjacent gap',
        why=='path occupied',r['signalForOurApproach']=='green',min(100.,line if line is not None else 100.),
        min(55.,gap if gap is not None else 55.),pocket is not None,min(100.,100. if pocket is None else pocket)]


def predict(names,h,state,p,m):
    if not applies(names,state):return p
    x=np.r_[1.,np.clip((features(names,h,state,p,m)-m['mu'])/m['sd'],-4.,4.)]
    probabilities=1./(1.+np.exp(-np.clip(m['weights']@x,-30.,30.)))
    cut=float(m['cut'][0]);old=names[int(np.argmax(p))]
    want='abort_change' if np.min(probabilities)>cut else 'yield' if np.max(probabilities)<1-cut else old
    if old==want:return p
    q=np.asarray(p,dtype='f8').copy();i=names.index(old);j=names.index(want);q[i],q[j]=q[j],q[i];return q


class RecoveryChoice:
    def __init__(self,path,parent):
        with safe_open(path/FILE,framework='numpy') as f:
            meta=f.metadata()
            if meta.get('schema')!=SCHEMA or meta.get('parent')!=hashlib.sha256(parent.read_bytes()).hexdigest():raise ValueError("Incompatible recovery checkpoint")
            self.m={k:f.get_tensor(k) for k in f.keys()}
        m=self.m
        if not (m['basis'].shape[0]==len(m['center']) and m['weights'].ndim==2 and len(m['weights'])>=2 and
                m['weights'].shape[1]==len(m['mu'])+1 and m['mu'].shape==m['sd'].shape and np.min(m['sd'])>0 and
                m['cut'].shape==(1,) and .5<m['cut'][0]<1 and all(np.all(np.isfinite(v)) for v in m.values())):raise ValueError("Invalid recovery readout")
    def predict(self,n,h,s,p):return predict(n,h,s,p,self.m)
