"""Train optical residual quantiles on four independent trips and reload before independent evaluation."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from safetensors.numpy import save_file,load_file
from drivers.local_vision.corridor_forest import H,predict_forest,predict_strips,proposed_lead
from drivers.local_vision.cruise import following_target
from demonstration_seeds import splits


def dataset(root,seeds):
    ds=[]
    for seed in seeds:
        with np.load(root/f"{seed}.npz",allow_pickle=False) as d:
            x,b,y,m=[d[k] for k in ("x","base","y","m")]
        if not all(np.isfinite(a).all() for a in (x,b,y,m)) or np.any(np.diff(m[:,0])<=0):
            raise ValueError("Invalid optical trip")
        ds.append((x,b,y.transpose(0,2,1,3),m,np.full(len(x),seed)))
    return tuple(np.concatenate(t) for t in zip(*ds))


def pack(name,fitted):
    seq=[v[0].nodes for v in fitted._predictors]
    forest=np.zeros((len(seq),max(map(len,seq)),6))
    for i,t in enumerate(seq):
        forest[i,:len(t)]=np.stack([t[k] for k in ("feature_idx","num_threshold","left","right","is_leaf","value")],axis=1)
    return {name+"_nodes":forest,name+"_bias":fitted._baseline_prediction.reshape(1)}


def train(d,depth):
    x,b,y,m,s=d
    groups=Counter((k,int(fr)//600) for k,fr in zip(s,m[:,0]))
    w=np.array([1/np.sqrt(groups[k,int(fr)//600]) for k,fr in zip(s,m[:,0])])
    for seed in np.unique(s):w[s==seed]/=w[s==seed].sum()
    w *= len(s)/w.sum()
    xf=x.reshape(-1,x.shape[-1]); model={}
    for name,q in (("med",.5),("low",.05)):
        for i in range(3):
            key=f"{name}{i}"
            weights=w[:,None]*np.array([.75,1.8,.75])[None,:]*(1+.8*(y[:,:,i,0]<24))
            net=HistGradientBoostingRegressor(loss="quantile",quantile=q,max_iter=95,learning_rate=.07,
                    max_leaf_nodes=depth,min_samples_leaf=40,l2_regularization=2.,early_stopping=False,random_state=313)
            net.fit(xf,(y[:,:,i,0]-b[:,:,i]).reshape(-1),sample_weight=weights.reshape(-1));model.update(pack(key,net))
            # Exercise branches and prove portable inference agrees before model selection.
            test=xf[::19];np.testing.assert_allclose(predict_forest(test,model,key),net.predict(test),atol=1e-7,rtol=0)
    return model


def metrics(d,med,low,margin):
    x,b,y,m,s=d
    fr,v,raw,closing,per,standing,cap=m.T; truth=y[:,1,:,0]; vuln=y[:,1,:,1]
    g,lead=proposed_lead(low[:,1,:],raw,v,closing,margin);old=np.maximum(0,v-closing)
    f=np.vectorize(following_target,otypes=[float])
    use=(per>0)&(g>=2.95)&(lead>old+.6)&(f(cap,v,lead,g)>f(cap,v,old,raw)+.4)
    ramp=g[:,None]+lead[:,None]*H
    bad=((ramp>truth+.001)|(vuln<=ramp+.6)).any(1)
    near=truth[:,1:]<24;adjy=y[:,:,:,0][:,[0,2],:];adj=adjy<24
    err=lambda a,k:float(np.abs(a[k]).mean())
    return dict(frames=len(m),occupied=int(near.sum()),futureMAE=err(med[:,1,1:]-truth[:,1:],near),
            velocityMAE=err(b[:,1,1:]-truth[:,1:],near),persistenceMAE=err(raw[:,None]-truth[:,1:],near),
            currentMAE=err(med[:,1,0]-truth[:,0],truth[:,0]<24),
            adjacentMAE=err(med[:,[0,2],:]-adjy,adj),adjacentBaseMAE=err(b[:,[0,2],:]-adjy,adj),
            eligible=int(per.sum()),offers=int(use.sum()),unsafe=int((use&bad).sum()),
            vulnerable=int((use&(vuln<=ramp+.6).any(1)).sum()),
            windows=len({(int(ss),int(ff)//600) for ss,ff in zip(s[use],fr[use])}),
            coverage=float(np.mean(y[:,:,:,0]>=low-margin)))


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    ss=splits(True);tr=dataset(root,ss["train"]);val=dataset(root,ss["validation"])
    records=[];best=None
    for leaves in (9,23):
        net=train(tr,leaves); med=predict_strips(val[0],val[1],net,"med");low=predict_strips(val[0],val[1],net,"low")
        for margin in (.15,.4,.8,1.3,2.):
            r=metrics(val,med,low,margin);records.append(dict(leaves=leaves,margin=margin,**r))
            ok=not r["unsafe"] and r["windows"]>=3 and r["futureMAE"]<min(r["velocityMAE"],r["persistenceMAE"])
            rank=(ok,-r["futureMAE"],-r["unsafe"],r["windows"],margin)
            if best is None or rank>best[0]:best=rank,margin,leaves,net,r
        print(json.dumps(records[-1]),flush=True)
    rank,margin,leaves,net,v=best
    net["margin"]=np.array([margin]);file=out/"camera-optical-corridors.safetensors";save_file(net,str(file))
    restored=load_file(str(file));test=dataset(root,ss["test"])
    te=metrics(test,predict_strips(test[0],test[1],restored,"med"),predict_strips(test[0],test[1],restored,"low"),margin)
    good=te["futureMAE"]<min(te["velocityMAE"],te["persistenceMAE"])
    rep=dict(validation=records,selected=dict(leaves=leaves,margin=margin,validation=v),test=te,
          passedPerception=good and v["futureMAE"]<min(v["velocityMAE"],v["persistenceMAE"]),
          passedDrivingCandidate=bool(rank[0] and good and te["windows"]>=3 and not te["unsafe"]),trainingFrames=len(tr[0]))
    (out/"report.json").write_text(json.dumps(rep,indent=2))
    print(json.dumps({k:v for k,v in rep.items() if k!="validation"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","out"):p.add_argument(n,type=Path)
    run(**vars(p.parse_args()))
