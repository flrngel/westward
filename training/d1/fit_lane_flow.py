"""Train, cross-fit and reload a local model of four-to-twelve-second traffic movement."""
import argparse,json
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file,load_file
from sklearn.ensemble import HistGradientBoostingRegressor
from demonstration_seeds import splits
from drivers.local_vision.corridor_forest import predict_forest
from fit_optical_corridors import pack
from teacher_queue_returns import sha


def read(root,seeds):
    rows=[]
    for s in seeds:
        path=root/f"{s}.npz";receipt=json.loads((root/f"{s}.json").read_text())
        if receipt["seed"]!=s or receipt["sha256"]!=sha(path) or receipt["matchedRecordedActors"]<=0:raise ValueError("Wrong physical measurements")
        with np.load(path,allow_pickle=False) as z:
            x,y,velocity,meta=(z[k] for k in ("X","Y","velocity","meta"))
        if len(x)!=receipt["tracked"] or not len(x) or not all(np.isfinite(a).all() for a in (x,y,velocity,meta)):raise ValueError("Incomplete training trip")
        rows.append((x,y,velocity,meta,np.full(len(x),s)))
    return tuple(np.concatenate(a) for a in zip(*rows,strict=True))


def fit(data,leaf):
    X,Y,v,loc,ss=data
    _,cluster,counts=np.unique(np.stack([ss,loc[:,0]//600],axis=1),axis=0,return_inverse=True,return_counts=True)
    w=1./np.sqrt(counts[cluster])
    for s in np.unique(ss):w[ss==s]/=w[ss==s].sum()
    w*=len(w)/w.sum();b={}
    for j in range(3):
        tree=HistGradientBoostingRegressor(loss="absolute_error",max_iter=70,max_leaf_nodes=leaf,min_samples_leaf=28,l2_regularization=1.5,
            learning_rate=.075,early_stopping=False,random_state=326)
        tree.fit(X,Y[:,j],sample_weight=w);b.update(pack(f"flow{j}",tree))
        probe=X[::11];np.testing.assert_allclose(predict_forest(probe,b,f"flow{j}"),tree.predict(probe),atol=1.e-8,rtol=0)
    return b


def measure(data,b):
    x,y,v,loc,ss=data;p=np.stack([np.clip(predict_forest(x,b,f"flow{j}"),0.,36.) for j in range(3)],axis=1)
    loss=abs(y-p);old=abs(y-v[:,None]);long=loss[:,1:].mean();velocity=old[:,1:].mean()
    slow=y[:,1:].mean(axis=1)<2.
    return dict(examples=len(x),paceMAE=loss.mean(0).tolist(),velocityMAE=old.mean(0).tolist(),
                improvement=float(1-long/max(1.e-8,velocity)),slowCount=int(slow.sum()),
                slowPaceMAE=float(loss[slow,1:].mean()) if slow.any() else None,slowVelocityMAE=float(old[slow,1:].mean()) if slow.any() else None)


def run(root,out):
    split=splits(True);tr=read(root,split['train']);val=read(root,split['validation'])
    out.mkdir(parents=True,exist_ok=True);history=[];best=None
    for leaf in (5,11):
        b=fit(tr,leaf);v=measure(val,b);history.append(dict(leaf=leaf,**v))
        if best is None or v['improvement']>best[0]:best=v['improvement'],leaf,b,v
    _,leaf,b,v=best;file=out/"pace.safetensors";save_file(b,str(file));frozen=load_file(str(file));np.testing.assert_allclose(measure(val,frozen)["paceMAE"],v["paceMAE"],rtol=0,atol=0)
    folds={}
    for s in split["train"]:
        others=[n for n in split["train"] if n!=s];net=fit(read(root,others),leaf);path=out/f"excluding-{s}.safetensors";save_file(net,str(path));folds[s]=measure(read(root,[s]),load_file(str(path)))
    test=measure(read(root,split["test"]),frozen)
    slow=lambda r:r["slowCount"]>=10 and r["slowPaceMAE"]<=r["slowVelocityMAE"]+.15
    passed=bool(v['improvement']>=.08 and test['improvement']>=.08 and sum(q['improvement']>0 for q in folds.values())>=3 and slow(v) and slow(test))
    r=dict(passed=passed,trainingSeeds=list(split["train"]),validationSeeds=list(split["validation"]),testSeeds=list(split["test"]),
           trainingExamples=len(tr[0]),validation=history,selectedLeaves=leaf,independent=test,leaveOneTripOut=folds,weights=sha(file))
    (out/"report.json").write_text(json.dumps(r,indent=2,allow_nan=False));print(json.dumps(r),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("out",type=Path);run(**vars(p.parse_args()))
