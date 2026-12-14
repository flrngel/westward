"""Offline all-body clearance along an ordered camera path, including the car's swept corners."""
import argparse, gzip, hashlib, json, math
from collections import Counter
from pathlib import Path
import numpy as np
from label_body_motion import transform
from drivers.local_vision.cruise import following_target

TEACHERS=(8421,11003,152003,152009,17389,29443)

def sweep(path):
    # Swept front and rear body along the preview. Intersect the linearly translated
    # oriented ego rectangle against each other rectangle by clipping in four axes.
    p=np.asarray(path,dtype=float)
    if p.ndim!=2 or len(p)<3 or p.shape[1]!=2:return
    p=p[p[:,1]>=0].copy()
    if len(p)<3 or np.min(np.diff(p[:,1]))<=0:return
    p[0]=0
    lens=np.linalg.norm(np.diff(p,axis=0),axis=1)
    if np.min(lens)<.01 or len(lens)<2 or sum(lens)<22:return
    u=np.diff(p,axis=0)/lens[:,None];n=np.column_stack((u[:,1],-u[:,0]))
    return p[:-1],u,n,lens,np.r_[0.,np.cumsum(lens[:-1])]

def clearance(curve,actors,obs,*,limit=30.):
    p,u,n,lengths,starts=curve
    cars=[];ids=[]
    for k,t in actors.items():
        x,z,y,w,l=transform(t,obs)
        if z+l*.5+2.33<0 or z-l*.5>limit+12 or abs(x)>max(15.,limit-15.):continue
        cars.append([x,z,y,w,l]);ids.append(k)
    if not cars:return limit,None
    x,z,y,w,l=np.asarray(cars).T
    a=np.stack([np.sin(y),np.cos(y)],axis=1)[:,None,:]
    b=np.stack([np.cos(y),-np.sin(y)],axis=1)[:,None,:]
    delta=np.column_stack([x,z])[:,None,:]-p
    lo=np.zeros((len(cars),len(p)));hi=lo+lengths
    dot=lambda v,t:(v*t).sum(axis=-1)
    for axis in (u,n,a,b):
        radius=(np.abs(dot(u,axis))*2.33+np.abs(dot(n,axis))*.99+
                np.abs(dot(a,axis))*l[:,None]*.5+np.abs(dot(b,axis))*w[:,None]*.5+.17)
        x0=dot(delta,axis);dv=dot(u,axis);flat=np.abs(dv)<1e-7
        inv=1./np.where(flat,1.,dv);v=x0*inv;ext=radius*np.abs(inv)
        lo=np.maximum(lo,np.where(flat,np.where(np.abs(x0)>radius,np.inf,-np.inf),v-ext))
        hi=np.minimum(hi,np.where(flat,np.inf,v+ext))
    hits=np.where(lo<=hi,lo+starts,np.inf)
    idx=np.argmin(hits);d=hits.flat[idx]
    return (float(d),ids[idx//len(p)]) if d<limit else (limit,None)

def load_truth(path):
    with gzip.open(path,'rt')as f:
        found={}
        for line in f:
            q=json.loads(line);found[q['frame']]=(q['observer'],{a[0]:a for a in q['actors']})
        return found

SECTIONS={481091:'round390/small',439031:'round379/small/439031',367021:'round379/small/367021'}

def camera_source(root,seed,native):
    if native:
        if seed==11003:return root/'round391/source/11003.jsonl',root/'round404/truth'
        return root/SECTIONS[seed]/'reference.jsonl',root/'round415/truth'
    if seed not in TEACHERS:raise ValueError("Unregistered teacher")
    return root/'round311/corpus'/str(seed)/'camera-choices.jsonl.gz',root/'round393/browser'

def audit(root,out,seed,native):
    src,truth=camera_source(root,seed,native)
    if native:
        with src.open('rb')as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    else:
        d=src.parent
        c=json.loads((d/'complete.json').read_text());sha=c['source']
        with gzip.open(src,'rb')as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=c['cameraArchive']['sha256']:raise ValueError('Unverified camera archive')
    receipt=json.loads((truth/f'{seed}.json').read_text())
    if receipt['source']!=sha or not receipt['complete'] or receipt['seed']!=seed:raise ValueError('Unpaired source')
    traffic=load_truth(truth/f'{seed}.jsonl.gz');name=('native-' if native else 'instructor-')+str(seed)
    stats=Counter();out.mkdir(exist_ok=True,parents=True)
    with (src.open() if native else gzip.open(src,'rt')) as f,gzip.open(out/(name+'.jsonl.gz'),'wt')as sink:
        for line in f:
            r=json.loads(line);fr=r['observationFrame' if native else 'frame']
            s=r['roadScene' if native else 'scene'];o=r['observation'];na=o['routeEstimate'];vis=o['vision'];v=o['vehicle']['wheelSpeedMps']
            if fr+60 not in traffic or fr not in traffic:continue
            plan=s['plans'][1]
            if plan['name'] not in ('proceed','approach_stop','approach_junction','approach_crosswalk'):continue
            lane=sweep(plan['path']);g=vis['frontGapM']
            if lane is None or g is None or not 0<g<=30 or v<0:continue
            w,cars=traffic[fr];dist,owner=clearance(lane,cars,w);lead=max(0.,v-(vis['closingMps']or 0.))
            cap=na['curveSpeedMph']*.44704;nominal=following_target(cap,v,lead,g)
            # Use the same ordered lane in the same physical frame for all future actors.
            future=[];kinds=[]
            for i in (12,24,36,60):
                more=traffic[fr+i][1];d,k=clearance(lane,more,w)
                future.append(round(d,3));kinds.append(more[k][1] if k else None)
            stats['labeled']+=1
            if plan['allowed'] and plan['name']=='proceed' and not s['rule'] and cap>v+.5 and nominal<v+.5:
                stats['restricted']+=1
                if dist>g+4:stats['underRange']+=1
                if future[2]>g+.6*(lead+2):stats['underTravel']+=1
            row=dict(frame=fr,owner=owner,kind=cars[owner][1] if owner else None,meters=round(dist,3),future=future,kinds=kinds,
                     nominal=round(nominal,3),speed=v,raw=g,lead=lead,cap=cap,allowed=plan['allowed'],name=plan['name'],rule=s['rule'])
            sink.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
    stats=dict(stats);(out/(name+'.json')).write_text(json.dumps(dict(seed=seed,source=sha,**stats),indent=2));print(name,stats,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('root',type=Path);ap.add_argument('out',type=Path);ap.add_argument('--sections',action='store_true');args=ap.parse_args()
    if args.sections:
        for seed in SECTIONS:audit(args.root,args.out,seed,True)
        raise SystemExit
    audit(args.root,args.out,11003,True)
    for seed in TEACHERS:audit(args.root,args.out,seed,False)
