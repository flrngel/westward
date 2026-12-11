"""Learn the encounter station of oncoming traffic using detached, registered physical tapes."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
from measure_corridor import camera_source,TEACHERS,SECTIONS,load_truth,transform
from drivers.local_vision.approaching_arc import sample,reference

def measure(root,out,seed,native):
    source,truth=camera_source(root,seed,native);d=json.loads((truth/f'{seed}.json').read_text())
    if native:
        with source.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    else:
        receipt=json.loads((source.parent/'complete.json').read_text());sha=receipt['source']
        with gzip.open(source,'rb')as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=receipt['cameraArchive']['sha256']:raise ValueError('Changed photos')
    if sha!=d['source'] or not d['complete'] or seed!=d['seed']:raise ValueError('Unverified physical labels')
    traffic=load_truth(truth/f'{seed}.jsonl.gz')
    name=('native-'if native else 'teacher-')+str(seed);count=overlap=hard=0
    with (source.open()if native else gzip.open(source,'rt'))as f,gzip.open(out/(name+'.jsonl.gz'),'wt')as sink:
        for line in f:
            r=json.loads(line);fr=r['observationFrame'if native else 'frame']
            if fr+180 not in traffic:continue
            o=r['observation'];s=r['roadScene'if native else 'scene'];p=s['plans'][1];lane=s['lane'];v=o['vehicle']['wheelSpeedMps']
            if p['name']!='proceed' or 'turnApexAheadM'in p or s.get('laneEndAheadM') is not None or v<0:continue
            j=s['junction'];junction=bool(s['crosswalk'] or j and abs(j['distanceM'])<23)
            obs,current=traffic[fr];nearby=None
            for actor in s['actors']:
                x=sample(actor,lane,junction,v)
                if x is None:continue
                if nearby is None:nearby=[(k,transform(a,obs)) for k,a in current.items()if a[1]in ('car','van','truck','bus')]
                def cost(box):
                    dx,dz=box[:2]-x[:2]
                    return math.hypot(dx,dz*.35)
                ranks=sorted((cost(box),k)for k,box in nearby)
                if not ranks or ranks[0][0]>2.0 or len(ranks)>1 and ranks[1][0]-ranks[0][0]<.6:continue
                key=ranks[0][1];q=transform(current[key],obs)
                cars=[traffic[fr+12*i][1].get(key)for i in range(1,16)]
                if not all(cars):continue
                boxes=np.stack([transform(a,obs)for a in cars])
                t=np.arange(1,16)/5;mode=int(np.argmin(np.abs(boxes[:,1]-v*t)));at=boxes[mode]
                lt=reference(lane,at[1])
                if lt is None:continue
                lateral=(at[0]-lt[0])/math.hypot(1,lt[1])
                vz=(at[1]-q[1])/t[mode]
                timed=np.array([[0.,0.,0.],*p['timed']])
                explicit=(p['conflict']or {}).get('actor')==actor['id'];hard+=explicit
                a=dict(seed=seed,frame=fr,native=native,id=key,explicit=explicit,features=x.tolist(),lane=[pt[:2]for pt in lane],axis=actor['footprint']['axisDeg'],
                       nextOffset=lateral,velocity=vz,timed=timed.tolist(),truth=boxes.tolist(),current=q.tolist())
                sink.write(json.dumps(a,separators=(',',':'),allow_nan=False)+'\n');count+=1
    print(name,count,hard,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    for s,n in [(11003,True)]+[(k,False)for k in TEACHERS]+[(k,True)for k in SECTIONS]:measure(a.root,a.out,s,n)
