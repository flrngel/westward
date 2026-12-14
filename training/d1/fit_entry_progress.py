"""Supervise relative D1 pass logits with independently measured gains through the next two minutes."""
import argparse,copy,json,shutil
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from safetensors.numpy import save_file
from demonstrated_choices import extract
from drivers.local_vision.entry_progress import features,pair,predict,validate,SCHEMA
from drivers.local_vision.lane_decisions import FILE
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from fit_lane_decisions import assemble
from fit_passing_horizon import prepare
from native_entry_examples import measured, independent_pairs
from reuse_answer_slots import prepare as reuse
from teacher_queue_returns import sha

def evidence(r):
    n,h,s,p,b,loc=r;ab=pair(n,s,p)
    if ab is None or ab[1] not in b:return None
    arm=b[ab[1]];a=arm['shift'];t=arm['keep']
    if not a['valid'] or not t['valid']:raise ValueError('Unverified branch')
    return [a[k]-t[k] for k in ('mid','end')]

def fit(rows,reg,native_share=None,clock_target=None,temporal_evidence=False):
    rr=[r for r in rows if evidence(r) is not None];hh=np.stack([h/max(1e-8,np.linalg.norm(h)) for _,h,*_ in rr]).astype('f8');u=hh.mean(axis=0)
    _,_,vt=np.linalg.svd(hh-u,full_matrices=False);m=dict(center=u,basis=vt[:2].T,horizonInput=np.ones(1),nativeMenuOnly=np.ones(1))
    if temporal_evidence:m["motionEvidence"]=np.ones(1)
    xf=[];base=[];ys=[];weight=[];locs=[]
    for r in rr:
        f,z=features(*r[:4],m);a,b=evidence(r);gain=(a+b)/2 if a*b>0 else 0.
        if clock_target is None:
            target=.5+.475*np.tanh(gain/34);confidence=.4+min(2.,abs(gain)/55)
        else:
            dt=clock_target(r)
            if dt is None:raise ValueError("Missing observed crossing times")
            target=.5+.475*np.tanh(dt/6.);confidence=.4+min(2.,abs(dt)/8.)
        xf.append(f);base.append(z);ys.append(target);weight.append(confidence);locs.append(r[5][:2])
    x=np.asarray(xf);m['mean']=x.mean(axis=0);m['scale']=np.maximum(.01,x.std(axis=0));x=np.c_[np.ones(len(x)),np.clip((x-m['mean'])/m['scale'],-3.,3.)]
    w=np.asarray(weight);cnt=Counter(locs)
    for j,l in enumerate(locs):w[j]/=cnt[l]
    for sid in {l[0] for l in locs}:
        yes=np.array([l[0]==sid for l in locs]);w[yes]/=w[yes].sum()
    w/=w.sum()
    if native_share is not None:
        native=np.array([l[1]<0 for l in locs])
        if native.any() and (~native).any():
            w[native]*=native_share/w[native].sum()
            w[~native]*=(1-native_share)/w[~native].sum()
    y=np.asarray(ys)
    def loss(beta):
        z=np.asarray(base)+x@beta;pen=reg*beta
        return float(w@(np.logaddexp(0,z)-y*z)+.5*beta@pen),x.T@(w*(expit(z)-y))+pen
    m['entryProgress']=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B').x;validate(m);return m

def grade(rows,m):
    windows=defaultdict(list);changes=0;unsupported=0;held=[]
    for r in rows:
        n,h,s,p,b,loc=r;old=n[np.argmax(p)];new=n[np.argmax(predict(n,h,s,p,m))]
        if loc[1]<0:held.append((loc[0],loc[2],new))
        signed=evidence(r);val=[0.,0.]
        if new!=old:
            if signed is None:unsupported+=1;continue
            changes+=1;sign=1 if new.startswith('change_') else -1;val=[d*sign for d in signed]
        windows[loc[:2]].append(val)
    values=[np.mean(a,axis=0) for a in windows.values()]
    return dict(changes=changes,unsupported=unsupported,win=sum(int(min(u)>6) for u in values),
                loss=sum(int(min(u)<-6) for u in values),downsideM=float(sum(max(0.,-.5*sum(u)) for u in values)),gain=float(sum(.5*sum(u) for u in values)),student=held)

def run(root,timed,cams,navs,witness,source,parent,cache,forks,out,paired=None):
    data,media,stats=prepare(root,timed,cams,navs,witness,out);actual=[]
    with (data/'train.jsonl').open('a') as w:
        for folder in forks:
            seed=json.loads((folder/'stay.result.json').read_text())['seed']
            row,s=measured(source,folder,navs/f'{seed}-itinerary.json',parent,media/'native')
            if any(v['frame']==s['frame'] and v['seed']==s['seed'] for v in actual):raise ValueError('Duplicate native comparison')
            actual.append(s);w.write(json.dumps(row,allow_nan=False)+'\n')
        if paired:
            other = list(independent_pairs(paired, parent, media))
            if not other:
                rep=dict(passed=False,reason="No independently reproduced safe native entry pairs",native=actual)
                (out/"report.json").write_text(json.dumps(rep,indent=2));return
            for row,s in other:
                if any((v["seed"],v["frame"])==(s["seed"],s["frame"]) for v in actual):
                    raise ValueError("Duplicate native entry site")
                actual.append(s);w.write(json.dumps(row,allow_nan=False)+"\n")
    rep=dict(passed=False,population=stats,native=actual)
    target={(s['seed'],s['frame']):s['passChoice'] if min(s['relativeProgressM'])>6 else 'proceed' for s in actual
            if min(s['relativeProgressM'])>6 or max(s['relativeProgressM']) < -6}
    reuse(media,data,cache);raw=extract(media,data);base=ManeuverAdapter(parent);rows={g:assemble(rs,base) for g,rs in raw.items()}
    cv=[]
    for reg in (.05,.2,.8):
        rr=[]
        for sid in sorted({r[5][0] for r in rows['train']}):
            m=fit([r for r in rows['train'] if r[5][0]!=sid],reg);rr.append(grade([r for r in rows['train'] if r[5][0]==sid],m))
        cv.append((sum(q['loss'] for q in rr),-sum(q['gain'] for q in rr),-reg,reg))
    reg=min(cv)[-1];m=fit(rows['train'],reg);tr=grade(rows['train'],m);v=grade(rows['validation'],m)
    rep.update(trainingCV=cv,regularization=reg,training=tr,validation=v)
    ok=all(target.get((seed,f),k)==k for seed,f,k in tr['student']) and len(tr['student'])==len(actual) and v['unsupported']==0 and v['loss']==0 and v['win']>0
    if ok:
        te=grade(rows['test'],m);rep['independent']=te;ok=te['unsupported']==0 and te['loss']==0 and te['gain']>=0
    if ok:
        ck=out/'checkpoint';ck.mkdir(exist_ok=True)
        for f in parent.glob('*.safetensors'):shutil.copy2(f,ck/f.name)
        save_file({k:np.ascontiguousarray(t,'f8') for k,t in m.items()},str(ck/FILE),metadata={'schema':SCHEMA,'parent':sha(ck/WEIGHTS)})
        loaded=ManeuverAdapter(ck)
        for g,rr in raw.items():
            for (n,h,s,p,*_),r in zip(rr,rows[g],strict=True):
                np.testing.assert_allclose(loaded.predict(n,h,s,p),predict(n,h,s,r[3],m),rtol=0,atol=1e-9)
        rep.update(passed=True,verifiedAfterReload=sum(map(len,raw.values())))
    else:rep['reason']='The native choices or independent measured returns did not justify a new drive'
    (out/'report.json').write_text(json.dumps(rep,indent=2,allow_nan=False));print(rep,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','timed','cams','navs','witness','source','parent','out'):p.add_argument(k,type=Path)
    p.add_argument('--paired',type=Path);p.add_argument('--cache',type=Path,nargs='+',required=True);p.add_argument('--forks',type=Path,nargs='+',required=True);run(**vars(p.parse_args()))
