"""Fit D1's hold versus abort answer on matched, measured, independently safe continuations."""
import argparse,collections,json,shutil
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from safetensors.numpy import save_file
from demonstrated_choices import extract
from demonstration_seeds import splits
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.recovery_choice import FILE,SCHEMA,applies,features,predict
from teacher_queue_returns import sha


def score(rows,m):
    by=collections.defaultdict(list);changes=0;losses=0
    for n,h,s,p,d,loc in rows:
        ref=n[int(np.argmax(p))];q=n[int(np.argmax(predict(n,h,s,p,m)))]
        if ref==q:continue
        changes+=1;gain=d*(1 if q=='abort_change' else -1);by[(loc[0],loc[1])].append(gain);losses+=gain < -6
    g=list(map(np.mean,by.values()))
    return dict(changed=changes,harmful=losses,winningWindows=sum(int(v>6) for v in g),signedGainM=float(sum(g)))


def good(v):return v['winningWindows']>=1 and v['signedGainM']>8 and not v['harmful']


def run(cases,media,parent,out):
    data=out/'data';data.mkdir(parents=True,exist_ok=True);stats={}
    for k,seeds in splits(True).items():
        items=[];sign=[set(),set()]
        for seed in seeds:
            d=cases/str(seed);p=d/'cases.jsonl';receipt=json.loads((d/'receipt.json').read_text())
            if receipt['cases']!=sha(p) or receipt['seed']!=seed:raise ValueError("Unverified recovery outcomes")
            for l in p.open():
                row=json.loads(l);i=row['input'];y=row['target']['abortAdvantageM']
                if i['seed']!=seed or not applies(i['menu'],i['state']):raise ValueError("Wrong causal training menu")
                if abs(y)>6:sign[int(y>0)].add((seed,i['section']))
                items.append(row)
        (data/f'{k}.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in items));stats[k]=dict(cases=len(items),positive=len(sign[1]),negative=len(sign[0]))
    rep=dict(population=stats,passed=False)
    def done(reason):
        rep['reason']=reason;(out/'report.json').write_text(json.dumps(rep,indent=2,allow_nan=False));print(reason,stats,flush=True)
    if min(stats['train'][k] for k in ('positive','negative'))<2 or min(stats[k]['cases'] for k in stats)<2:
        return done('Insufficient measured signed or independent choices')
    raw=extract(media,data);rows={};base=ManeuverAdapter(parent)
    for k,rr in raw.items():rows[k]=[(n,h,s,base.predict(n,h,s,p),float(y['abortAdvantageM']),loc) for n,h,s,p,y,loc in rr]
    train=rows['train'];H=np.asarray([t[1] for t in train],dtype='f8');mu=H.mean(axis=0);_,_,V=np.linalg.svd(H-mu,full_matrices=False)
    m=dict(center=mu,basis=V[:min(5,len(train)-1)].T)
    X=np.stack([features(n,h,s,p,m) for n,h,s,p,_,_ in train]);m.update(mu=X.mean(0),sd=np.maximum(X.std(0),.03));X=np.c_[np.ones(len(X)),np.clip((X-m['mu'])/m['sd'],-4,4)]
    D=np.array([t[4] for t in train]);seed=np.array([t[5][0] for t in train]);windows=[t[5][:2] for t in train];prior=np.array([t[0][np.argmax(t[3])]=='abort_change' for t in train])
    y=np.where(abs(D)>6,D>0,prior).astype(float);models=[]
    for omitted in sorted(set(seed)):
        ix=seed!=omitted;G=[g for g,ok in zip(windows,ix) if ok];w=np.array([1./G.count(g) for g in G])
        for ss in set(seed[ix]):w[seed[ix]==ss]/=w[seed[ix]==ss].sum()
        w/=w.sum();Z=X[ix];Y=y[ix];reg=np.r_[.01,np.full(Z.shape[1]-1,.18)]
        def loss(th):
            v=Z@th;return w@(np.logaddexp(0,v)-Y*v)+.5*np.dot(reg*th,th),Z.T@(w*(expit(v)-Y))+reg*th
        opt=minimize(loss,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B')
        if not opt.success:raise ValueError(opt.message)
        models.append(opt.x)
    m['weights']=np.stack(models);best=None
    for cut in (.55,.62,.70,.8):
        m['cut']=np.array([cut]);q=score(rows['validation'],m)
        if good(q) and (best is None or (q['signedGainM'],cut)>best[0]):best=(q['signedGainM'],cut),q
    if not best:return done('No directional validation advantage')
    (_,cut),rep['validation']=best;m['cut']=np.array([cut]);ck=out/'checkpoint';ck.mkdir(exist_ok=True)
    for p in parent.glob('*.safetensors'):shutil.copy2(p,ck/p.name)
    save_file({k:np.ascontiguousarray(v,'f8') for k,v in m.items()},str(ck/FILE),metadata=dict(schema=SCHEMA,parent=sha(ck/WEIGHTS)))
    fresh=ManeuverAdapter(ck)
    for k,rr in raw.items():
        for (n,h,s,p,*_),(_,_,_,prior,_,_) in zip(rr,rows[k],strict=True):np.testing.assert_allclose(fresh.predict(n,h,s,p),predict(n,h,s,prior,m),atol=1e-9,rtol=0)
    rep['verifiedAfterReload']=sum(len(v) for v in rows.values());rep['test']=score(rows['test'],m);rep['passed']=good(rep['test']);done('Frozen independent performance measured')

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('cases','media','parent','out'):a.add_argument(k,type=Path)
    run(**vars(a.parse_args()))
