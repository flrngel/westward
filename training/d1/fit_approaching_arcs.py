"""Fit road-tangent-relative oncoming motion and test against physically measured swept occupancy."""
import argparse,gzip,json,math,hashlib,shutil
from safetensors.numpy import save_file
from drivers.local_vision.maneuver_features import WEIGHTS
from pathlib import Path
import numpy as np
from drivers.local_vision.approaching_arc import predict,encode,reference,load,FILE,SCHEMA
from label_body_motion import overlap
from measure_corridor import TEACHERS,SECTIONS

def learn(rows):
    # Downweight duplicate frames of one physical encounter.
    counts={}
    for q in rows:
        k=(q['seed'],q['native'],q['id']);counts[k]=counts.get(k,0)+1
    w=np.asarray([1/math.sqrt(counts[q['seed'],q['native'],q['id']]) for q in rows])
    a=np.stack([encode(r['features'])for r in rows]);b=np.array([[r['nextOffset']-r['features'][2],r['velocity']-r['features'][5]]for r in rows])
    b=np.clip(b,[-1.25,-10],[1.25,10]);return np.linalg.solve((a.T*w)@a+np.eye(a.shape[1])*2,(a.T*w)@b)
def evaluate(q,w,pad):
    x=np.array(q['features']);t=np.arange(1,16)/5;actual=np.array(q['truth']);origin=x[:2]
    alt=predict(x,q['lane'],w)
    vel=x[4:6]
    def box(delta,angle):return np.column_stack([origin+delta,np.deg2rad(q['axis']+angle),np.full(len(t),x[8]),np.full(len(t),x[9])])
    raw=box(t[:,None]*vel,0*t)
    if alt:
        steps=np.array([[0,0,0],*alt]);clock=np.arange(13)*.25
        pred=np.column_stack([np.interp(t,clock,c) for c in steps.T])
        fit=box(pred[:,:2],pred[:,2])
    else:
        fit=raw;pad=0
    preview=np.asarray(q['timed'])
    paths=[]
    for accel in (None,0,-3.2,3.55):
        if accel is None:
            px,pz=(np.interp(t,preview[:,0],preview[:,k])for k in (1,2))
        else:
            tt=t if accel>=0 else np.minimum(t,x[14]/3.2)
            pz=x[14]*tt+.5*accel*tt*tt;px=[reference(q['lane'],z)[0] for z in pz]
        paths.append(np.column_stack([px,pz,np.arctan2(np.gradient(px),np.maximum(.00001,np.gradient(pz)))]))
    hazard=lambda boxes,p:np.array([overlap(path,boxes,p)for path in paths])
    truth=hazard(actual,.12);old=hazard(raw,.09*t);new=hazard(fit,.09*t+pad)
    miss=old & ~new & truth;fixed=old & ~new & ~truth;added=~old & new & ~truth
    err=lambda p:float(np.mean(np.linalg.norm((p-actual)[:6,:2],axis=1)))
    return dict(n=1,updated=int(bool(alt)),mae=err(raw),fit=err(fit),truth=int(truth.any()),lost=int(miss.any()),fixed=int(fixed.any()),new=int(added.any()),help=int(fixed[0]and q['explicit']))
def grade(rows,w,pad):
    data=[z for q in rows if (z:=evaluate(q,w,pad))]
    if not data:return {'n':0}
    return {k:round(sum(r[k]for r in data)/(len(data) if k in ('mae','fit')else 1),3)for k in data[0]}
def run(root,out,parent):
    rows=[]
    for f in sorted(root.glob('*.jsonl.gz')):
        with gzip.open(f,'rt')as fp:rows.extend(json.loads(v)for v in fp)
    groups={k:[x for x in rows if x['seed'] in ss]for k,ss in [('train',TEACHERS[:4]),('validation',TEACHERS[4:5]),('test',TEACHERS[5:]),('native',SECTIONS)]}
    if sum(len(a)for a in groups.values())!=len(rows):raise ValueError('Unknown traffic')
    train=groups['train'];folds={}
    for pad in (.1,.25,.45):
        vals=[]
        for seed in TEACHERS[:4]:
            a=[q for q in train if q['seed']==seed];w=learn([q for q in train if q['seed']!=seed])
            vals.append(grade(a,w,pad))
        folds[pad]=vals
    ok=[p for p,g in folds.items() if all(z.get('n')and not z['lost'] for z in g) and sum(z['fixed']-z['new']for z in g)>0]
    rep=dict(folds=folds,passed=False)
    if ok:
        pad=max(ok,key=lambda p:(sum(v['fixed']-v['new']for v in folds[p]),p))
        w=learn(train);sets={k:grade(v,w,pad)for k,v in groups.items()}
        good=all(t['n'] and not t['lost'] and t['fit']<t['mae']for t in sets.values())
        good=good and sum(z['fixed']-z['new']for k,z in sets.items()if k!='train')>0 and sum(z['help']for k,z in sets.items()if k!='train')>=1
        rep.update(pad=pad,passed=good,sets=sets)
        if good:
            ck=out.parent/'checkpoint';ck.mkdir(exist_ok=True)
            shutil.copy2(parent/WEIGHTS,ck/WEIGHTS)
            save_file(dict(weights=w,pad=np.array([pad])),str(ck/FILE),metadata=dict(schema=SCHEMA,base=hashlib.sha256((ck/WEIGHTS).read_bytes()).hexdigest()))
            reread=load(ck/FILE,ck/WEIGHTS)
            if sets!={k:grade(v,*reread)for k,v in groups.items()}:raise ValueError("Reload changed proposals")
            rep['reloaded']=len(rows)
    out.write_text(json.dumps(rep,indent=2));print(rep.get('sets'),rep['passed'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('parent',type=Path);run(**vars(p.parse_args()))
