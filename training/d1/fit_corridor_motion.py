"""Train a lower-confidence estimate of unobstructed distance on the onboard steering arc."""
import argparse, gzip, hashlib, json, math, shutil
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from sklearn.ensemble import GradientBoostingClassifier
from measure_corridor import TEACHERS, SECTIONS, camera_source
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.corridor_motion import FILE,SCHEMA,features,eligible,score,load

def rows(root,seed,native):
    source,_=camera_source(root,seed,native)
    labels=root/('round415' if seed in SECTIONS else 'round414')/'labels'/ (('native-'if native else 'instructor-')+str(seed)+'.jsonl.gz')
    manifest=json.loads(labels.with_suffix('').with_suffix('.json').read_text())
    if native:
        with source.open('rb')as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    else:sha=json.loads((source.parent/'complete.json').read_text())['source']
    if manifest['source']!=sha or manifest['seed']!=seed:raise ValueError('Changed traffic source')
    with gzip.open(labels,'rt')as f:by_frame={q['frame']:q for q in map(json.loads,f)}
    with (source.open() if native else gzip.open(source,'rt')) as f:
        for line in f:
            r=json.loads(line);fr=r['observationFrame' if native else 'frame']
            if fr not in by_frame:continue
            q=by_frame[fr];s=r['roadScene' if native else 'scene'];o=r['observation'];x=features(o,s)
            if x is None:continue
            free=min(q['meters'],*q['future'][:3])-q['raw']
            yield (seed,fr,native,x,free,eligible(o,s))

def fit(a):
    x=np.stack([q[3] for q in a]);y=np.asarray([q[4]>=3. for q in a]);w=np.array([1.5 if q[5] else 1 for q in a])
    return GradientBoostingClassifier(n_estimators=80,max_depth=3,learning_rate=.08,min_samples_leaf=12,random_state=74).fit(x,y,sample_weight=w)

def report(a,p,cut):
    approvals=[z for z,v in zip(a,p,strict=True) if z[5] and v>=cut]
    return dict(samples=len(a),eligible=sum(int(z[5])for z in a),open=sum(int(z[5]and z[4]>=3)for z in a),
                accepted=len(approvals),unsafe=sum(int(z[4]<1.5)for z in approvals),
                support=len({(z[0],z[1]//300)for z in approvals}),minExtraM=round(min((z[4]for z in approvals),default=0),3))
def run(root,parent,out):
    out.mkdir(exist_ok=True,parents=True)
    data=[]
    for seed,native in [(s,False)for s in TEACHERS]+[(s,True) for s in (11003,*SECTIONS)]:
        a=list(rows(root,seed,native));data+=a;print(seed,native,len(a),flush=True)
    tr=[q for q in data if q[0]in TEACHERS[:4]]
    trainx=np.stack([q[3]for q in tr]);np.savez_compressed(out/'samples.npz',x=np.stack([q[3]for q in data]),meta=np.array([[*q[:3],*q[4:]]for q in data]))
    pp=np.zeros(len(tr));ss=np.array([q[0]for q in tr])
    for k in TEACHERS[:4]:
        est=fit([q for q in tr if q[0]!=k]);pp[ss==k]=est.predict_proba(trainx[ss==k])[:,1]
    cut=float(max(.75,np.nextafter(max(p for p,q in zip(pp,tr) if q[5]and q[4]<1.5),1.)))
    est=fit(tr);x=np.stack([q[3]for q in data]);p=est.predict_proba(x)[:,1]
    stats={'cross-validation':report(tr,pp,cut)}
    for k,subset in [('train',TEACHERS[:4]),('validation',TEACHERS[4:5]),('test',TEACHERS[5:]),('native',SECTIONS)]:
        mask=np.array([q[0]in subset for q in data])
        stats[k]=report([q for q in data if q[0]in subset],p[mask],cut)
    outc=dict(threshold=cut,stats=stats,passed=all(a['unsafe']==0 for a in stats.values()) and stats['cross-validation']['support']>=3 and sum(stats[k]['accepted']for k in ('validation','test','native'))>=2)
    if outc['passed']:
        ck=out/'checkpoint';ck.mkdir(exist_ok=True);shutil.copy2(parent/WEIGHTS,ck/WEIGHTS)
        trees=[];offset=[]
        for tree in est.estimators_[:,0]:
            t=tree.tree_;offset.append(len(trees));trees.extend(np.column_stack([t.children_left,t.children_right,t.feature,t.threshold,t.value[:,0,0]]))
        rate=est.init_.class_prior_[1];par=np.asarray([math.log(rate/(1-rate)),est.learning_rate,cut])
        pack=dict(trees=np.stack(trees),offset=np.array(offset,'i8'),parameters=par)
        save_file(pack,str(ck/FILE),metadata=dict(schema=SCHEMA,base=hashlib.sha256((ck/WEIGHTS).read_bytes()).hexdigest()))
        m=load(ck/FILE,ck/WEIGHTS);np.testing.assert_allclose([score(m,z)for z in x],p,atol=1e-12,rtol=0);outc['reloaded']=len(x)
    (out/'report.json').write_text(json.dumps(outc,indent=2));print(outc)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','parent','out'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
