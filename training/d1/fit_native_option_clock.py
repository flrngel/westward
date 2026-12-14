"""Fit D1's visual answer-space residual to repeated arrival times on independent native traffic."""
import argparse,hashlib,json,shutil
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from safetensors.numpy import save_file
from check_focus import frozen_model
from local_fit import capture,infer
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.native_option_value import FILE,SCHEMA,features,predict,load
SPLITS={"train":(11003,152009),"validation":(439031,),"test":(481091,367021)}
def danger(a):
    return any(a.get(k)for k in ("disabled","off","collisions","red","contacts","invalid"))
def label(z):
    if z.get("excluded"):return
    if not z['repeated']:raise ValueError('Unrepeated physical action')
    terminal = z.get("terminalTicks",16)
    if terminal not in (16,26):raise ValueError("Unsupported physical stopping check")
    expected=(4+terminal)*12
    hs=[]
    for k in ('hold','move'):
        a=z[k];q=a['proof'];short=a['prefix'];ok=(q['frames']==expected and short['frames']==48 and not danger(q)and not danger(short) and q["minimum"]>=.3 and q["minPerson"]>=.75 and q['endSpeed']<.4)
        hs.append(ok)
    if hs==[False,False]:return
    if hs[0]!=hs[1]:return (6. if hs[1]else -6.),hs
    if any(not(q:=z[k]['onward'])or danger(q)or(q['frames']!=2880 and not z[k]['arrived']) for k in ('hold','move')):return
    dt=[(48.8 if a is None else a)-(48.8 if b is None else b) for a,b in zip(z['hold']['times'],z['move']['times'],strict=True) if a is not None or b is not None]
    if not dt:return
    return float(np.mean(dt[-2:])),hs

def read(root,parent,out):
    head=ManeuverAdapter(parent);model=None;groups={};counts={}
    for split,seeds in SPLITS.items():
        rows=[];n=0
        for seed in seeds:
            folder=root/str(seed);rc=json.loads((folder/'complete.json').read_text());source=folder/'examples.jsonl'
            if rc['seed']!=seed or not rc['complete']or seed==61583:raise ValueError('Unverified sources')
            cache=out/(str(seed)+"-"+hashlib.sha256(source.read_bytes()).hexdigest()[:12]+".npz")
            if cache.exists():
                with np.load(cache)as f:stored={k:f[k]for k in f.files}
            else:stored={}
            fresh=False
            for l in source.open():
                r=json.loads(l);v=r['input'];n+=1;ret=label(r['target']);fr=str(v['frame']);s=v['state'];names=tuple(s['feasiblePaths'])
                if ret is None:continue
                if fr not in stored:
                    if model is None:model=frozen_model()
                    with capture(model.engine)as slot:d=infer(model,folder,v)
                    h=slot['hidden'];p=head.base_probabilities(names,h,s,np.array([d['probabilities'][k]for k in names]));stored[fr]=np.r_[p,h];fresh=True
                p,h=np.split(stored[fr],[len(names)]);verified=np.array([v['prior'][k] for k in names]);np.testing.assert_allclose(p,verified,atol=5e-6,rtol=1e-5)
                if names[np.argmax(p)]!=v['choice']:raise ValueError("Cached D1 did not choose the archived action")
                rows.append((names,s,p,h,v['name'],ret[0],ret[1],seed,int(v['station']//250),v['frame']))
            if fresh:np.savez_compressed(cache,**stored)
        groups[split]=rows;counts[split]=dict(exposures=n,usable=len(rows),seeds=sorted({r[7]for r in rows}),material=sum(abs(r[5])>=.4 for r in rows),unsafeAdvance=sum(not r[6][1] for r in rows))
    return groups,counts
def fit(rows,reg):
    norm=np.stack([r[3]/max(1e-9,np.linalg.norm(r[3]))for r in rows]);center=norm.mean(axis=0);axis=np.linalg.svd(norm-center,full_matrices=False)[2][0];m=dict(center=center,direction=axis,spread=np.array([max(.02,np.std((norm-center)@axis))]))
    xx=[];yy=[];orig=[];weights=[];freq=Counter((r[7],r[8],r[4])for r in rows)
    for names,s,p,h,name,dt,safe,seed,b,fr in rows:
        i,j,x=features(names,s,p,h,m);base=np.log(p[i]/p[j]);q=expit(dt/1.6)
        # A clock tie supports retaining the original vote, not teaching either action as certain.
        strength=min(1,abs(dt)/1.5);xx.append(x);yy.append((1-strength)*expit(base)+strength*q);orig.append(base);weights.append((1+min(3,abs(dt)/2))/freq[seed,b,name])
    x=np.stack(xx);y=np.array(yy);z=np.array(orig);w=np.array(weights);w/=w.sum()
    def loss(beta):
        a=z+x@beta
        return float(w@(np.logaddexp(0,a)-a*y)+.5*reg*(beta@beta)),x.T@(w*(expit(a)-y))+reg*beta
    m['beta']=minimize(loss,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B").x;return m
def grade(rows,m):
    changes=[];total=0.;harm=bad=useful=0
    for names,s,p,h,name,t,safe,seed,b,fr in rows:
        a=names[np.argmax(p)];q=predict(names,s,p,h,m);z=names[np.argmax(q)]
        if a==z:continue
        if {a,z}!={name,'yield'}:return dict(changes=0,invalid=True,seconds=-1e3,unsafe=1,harmful=1,useful=0,details=[])
        gain=t*(1 if z==name else -1);bad+=not safe[int(z==name)];total+=gain;harm+=gain<-.4;useful+=gain>=.4;changes.append(dict(seed=seed,frame=fr,original=a,trained=z,seconds=round(gain,3)))
    return dict(changes=len(changes),seconds=round(total,3),unsafe=bad,harmful=harm,useful=useful,details=changes)
def run(root,parent,out):
    out.mkdir(parents=True,exist_ok=True);groups,n=read(root,parent,out);tr=groups['train'];r=dict(population=n,passed=False)
    if len(tr)>=15:
        opts=[]
        for reg in (.02,.07,.2, .6):
            g=[]
            for fold in range(3):
                mask=lambda v:(v[8]+(1 if v[7]==152009 else 0))%3==fold
                train=[x for x in tr if not mask(x)];test=[x for x in tr if mask(x)]
                if not test or len(train)<8:continue
                g.append(grade(test,fit(train,reg)))
            if len(g)==3:opts.append((reg,g))
        r['cv']={str(k):[{n:v for n,v in z.items()if n!='details'}for z in g]for k,g in opts}
        good=[(k,g)for k,g in opts if sum(t['unsafe']for t in g)==0 and sum(t['useful'] for t in g)>=2 and sum(t['seconds']for t in g)>0 and min(t['seconds'] for t in g)>=-1.]
        if good:
            reg,_=max(good,key=lambda v:(sum(a['seconds']for a in v[1]),v[0]));m=fit(tr,reg);stats={k:grade(v,m)for k,v in groups.items()};r.update(reg=reg,sets=stats)
            if all(g['unsafe']==0 and g['seconds']>0 and g['useful']>=1 for g in stats.values()):
                ck=out/'checkpoint';ck.mkdir(exist_ok=True);shutil.copy2(parent/WEIGHTS,ck/WEIGHTS);pp=ck/WEIGHTS
                save_file(m,str(ck/FILE),metadata=dict(schema=SCHEMA,base=hashlib.sha256(pp.read_bytes()).hexdigest()));pack=load(ck/FILE,pp)
                for group in groups.values():
                    for names,s,p,h,*_ in group:np.testing.assert_allclose(predict(names,s,p,h,m),predict(names,s,p,h,pack),rtol=0,atol=1e-12)
                r.update(passed=True,reloaded=sum(len(z)for z in groups.values()))
    (out/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False));print(r,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','parent','out'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
