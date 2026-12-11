"""Certify bounded moving-leader envelopes on contiguous camera exposures by whole-trip cross-fitting."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file,load_file
from sklearn.ensemble import HistGradientBoostingClassifier
from demonstration_seeds import splits
from drivers.local_vision.optical_following import H,design,proposals,probabilities
from drivers.local_vision.corridor_forest import predict_forest
from fit_optical_corridors import dataset,pack


def inputs(d):
    x,b,y,m,s=d
    fr,v,raw,cl,perm,standing,lim=m.T
    gap,rates,gain=proposals(raw,cl,v,lim)
    ramp=gap[:,None,None]+rates[:,:,None]*H
    truth=y[:,1,:,0];vru=y[:,1,:,1]
    # Truth is read only here, from a detached collision-geometry recording.
    safe=((truth[:,None,:]>=ramp)&(vru[:,None,:]>ramp+.7)).all(-1)
    mask=(perm[:,None]>0)&(gap[:,None]>=2.95)&(gain>.4)
    return design(x[:,1,:],raw,cl,v,lim),safe,mask,ramp,truth,vru


def train(d):
    xx,safe,allow,*_=inputs(d)
    _,_,_,m,seeds=d;fr=m[:,0];ids=np.asarray(sorted(np.unique(seeds)))
    if len(ids)!=4:raise ValueError("Four independent driving trips required")
    counts=Counter(zip(seeds,(fr//600).astype(int)));w=np.array([1/np.sqrt(counts[s,int(f)//600]) for s,f in zip(seeds,fr)])
    model={}
    for i,omit in enumerate(ids):
        which=(seeds[:,None]!=omit)&allow
        sw=np.broadcast_to(w[:,None],allow.shape)[which].copy()
        sid=np.broadcast_to(seeds[:,None],allow.shape)[which]
        for seed in set(sid):sw[sid==seed]/=sw[sid==seed].sum()
        sw*=len(sw)/sw.sum()
        net=HistGradientBoostingClassifier(max_iter=115,learning_rate=.055,max_leaf_nodes=13,min_samples_leaf=24,
            l2_regularization=3.,early_stopping=False,random_state=315)
        net.fit(xx[which],safe[which],sample_weight=sw)
        key="fold"+str(i);model.update(pack(key,net))
        sl=xx[which][::11];np.testing.assert_allclose(predict_forest(sl,model,key),net.decision_function(sl),rtol=0,atol=1e-7)
    return model


def score(d,p,cut,span):
    *_,m,seeds=d
    x,safe,allow,ramp,truth,vru=inputs(d)
    fr=m[:,0];now=(p.min(-1)>=cut)&allow
    streak=np.zeros(2,dtype=int);chosen=np.full(len(fr),-1,dtype=int)
    for j,ok in enumerate(now):
        if not j or seeds[j]!=seeds[j-1] or fr[j]-fr[j-1]!=12:streak[:]=0
        streak=np.where(ok,streak+1,0);k=np.flatnonzero(streak>=span)
        if k.size:chosen[j]=k[-1]
    jj=np.nonzero(chosen>=0)[0];kk=chosen[jj]
    opt=ramp[jj,kk]-truth[jj]
    return dict(frames=len(fr),eligible=int(allow.any(1).sum()),availableSafe=int((safe&allow).any(1).sum()),certified=len(jj),
        unsafe=int((~safe[jj,kk]).sum()),vulnerable=int((vru[jj]<=ramp[jj,kk]+.7).any(-1).sum()),
        worstOverestimateM=max(0.,float(opt.max())) if len(jj) else 0.,windows=len({(int(seeds[j]),int(fr[j])//600) for j in jj}),
        inStandingQueue=int(m[jj,5].sum()),meanExtraMps=float(np.mean(np.where(kk,2.6,1.3))) if len(kk) else None)


def run(root,out):
    out.mkdir(exist_ok=True,parents=True);ss=splits(True);tr=dataset(root,ss["train"]);val=dataset(root,ss["validation"])
    model=train(tr);p=probabilities(inputs(val)[0],model);best=None;log=[]
    for span in (2,3,4):
        for cut in (.5,.6,.7,.77,.83,.88,.92,.95,.97,.99):
            m=score(val,p,cut,span);log.append([cut,span,m])
            if m["unsafe"] or m["windows"]<3:continue
            key=m["windows"],m["certified"],cut,span
            if best is None or key>best[0]:best=key,cut,span,m
    r=dict(passed=False,validation=log,trainingFrames=len(tr[0]))
    if best:
        _,cut,span,me=best;model["criteria"]=np.array([cut,span]);f=out/"optical-following.safetensors";save_file(model,str(f))
        restored=load_file(str(f));t=dataset(root,ss["test"]);pt=probabilities(inputs(t)[0],restored)
        q=score(t,pt,cut,span);r.update(passed=not q["unsafe"] and q["windows"]>=3,selected=[cut,span],selectedValidation=me,test=q,reloadVerified=len(pt))
    else:r["reason"]="No validation threshold covered three independent windows without an optimistic prediction"
    (out/"report.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in r.items() if k!="validation"}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","out"):p.add_argument(n,type=Path)
    run(**vars(p.parse_args()))
