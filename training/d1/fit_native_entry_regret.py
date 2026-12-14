"""Train a restricted D1 overtake readout from real native continuation outcomes."""
import argparse,copy,hashlib,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image
from safetensors.numpy import save_file
from demonstration_seeds import splits
from demonstrated_choices import extract
from fit_lane_decisions import assemble
from fit_passing_horizon import prepare,grade
from fit_route_lane_policy import learn
from grade_short_pass_drives import identity
from reuse_answer_slots import prepare as reuse
from teacher_queue_returns import sha
from drivers.local_vision.lane_decisions import FILE
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.route_lane_policy import SCHEMA,predict

def observed(witness,original,fork,parent):
    z=json.loads((witness/'case.json').read_text());i=copy.deepcopy(z['input'])
    seed=i['seed'];fr=i['frame'];end=fr+7200
    ref=json.loads((original.with_suffix('.result.json')).read_text());other=json.loads((fork/'stay.result.json').read_text())
    if (seed not in splits(True)['train'] or ref['seed']!=seed or ref['startFrame']!=0 or ref.get('initialAlternative')
        or ref.get('branchedFrom') or other['seed']!=seed or other['startFrame']!=fr or other['initialAlternative']!='proceed'
        or ref['policyRevision']!=other['policyRevision'] or ref['policyRevision']!=identity(parent)
        or any(ref[k]!=other[k] for k in ('routeIndex','trafficDensity','controlHz','instrumentHz','decisionInputSchema'))):raise ValueError('Different physical or model history')
    with Image.open(witness/i['image']) as im:
        if hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()!=i['pixels']:raise ValueError('Wrong training photo')
    arms={};first={};origin=None
    for tag,file in (('shift',original.with_suffix('.jsonl')),('keep',fork/'stay.jsonl')):
        clocks=[];start=None;seq=None;calls=0
        for l in file.open():
            q=json.loads(l);f=q['observationFrame'];op=q['operator'];d=q['decisionInterval']
            if tag=='shift' and f==fr-12:origin=op['remainingM']
            if f<fr:continue
            if f>=end:break
            if f!=fr+12*len(clocks) or op['frame']!=f+12 or op['trafficSeed']!=seed or op['motion']!='road' or op['disabled'] or op['collisions'] or op['contacts']['contacts'] or op['contacts']['peopleHit'] or any(a['aspect']=='red' for a in op.get('signalCrossings',[])):raise ValueError('Discontinuous or unsafe branch')
            if f==fr:
                first[tag]=(q['inputSHA256'],q['modelViewSHA256'],q['samples'],q['modelInput'],q['modelQuery'])
                start=d['maneuver'];seq=d['sequence']
                if d['authority']!=('experiment' if tag=='keep' else 'model') or start not in (('proceed',) if tag=='keep' else ('change_left','change_right',)):raise ValueError('Unobserved first arm')
            if (d['authority']=='experiment')!=(tag=='keep' and d['sequence']==seq):raise ValueError('Later intervention')
            if d['authority']=='guard' and list(q['modelInput']['feasiblePaths'])!=['yield']:raise ValueError('Discretionary intervention')
            if any(op['actualCommand'][k]!=v for k,v in q['command'].items()):raise ValueError('Different applied control')
            calls+=int(d['modelCalled']);clocks.append(op['remainingM'])
        if len(clocks)!=600 or origin is None:raise ValueError('Two physical minutes required')
        arms[tag]=dict(valid=True,incident=False,elapsedS=120,mid=origin-clocks[299],end=origin-clocks[-1],modelCalls=calls,selected=start)
    if first['shift']!=first['keep'] or first['shift'][1]!=i['pixels'] or list(first['shift'][3]['feasiblePaths'])!=i['menu']:raise ValueError('Unmatched first D1 decision')
    diffs=[arms['keep'][k]-arms['shift'][k] for k in ('mid','end')]
    if min(diffs)<=20 or arms['keep']['modelCalls']<1:raise ValueError('Unsupported two-horizon intervention')
    k=arms['shift']['selected'];i['image']='student/'+i['image'];i['section']=-i['frame']-1
    return dict(input=i,target=dict(arms={k:{**arms,'delta':-diffs[-1],'earlierSignedM':-diffs[0]}})),dict(seed=seed,frame=fr,gainM=diffs,arms=arms,reference=ref['policyRevision'],modelImage=i['pixels'])

def run(root,timed,cams,navs,witness,original,fork,parent,cache,out):
    data,media,stats=prepare(root,timed,cams,navs,witness,out)
    row,receipt=observed(witness,original,fork,parent)
    fn=data/'train.jsonl';existing=[json.loads(l) for l in fn.open()]
    if any(z['input']['pixels']==row['input']['pixels'] for z in existing):raise ValueError('Duplicate student preference')
    with fn.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    rep=dict(passed=False,teacherPopulation=stats,nativeTarget=receipt);(out/'evidence.json').write_text(json.dumps(rep,indent=2))
    reuse(media,data,[cache]);raw=extract(media,data);parent_head=ManeuverAdapter(parent);rows={k:assemble(v,parent_head) for k,v in raw.items()}
    def write(): (out/'report.json').write_text(json.dumps(rep,indent=2,allow_nan=False));print({k:v for k,v in rep.items() if k not in ('search','nativeTarget')},flush=True)
    def safe(score):return score['invalid']==0 and score['losingWindows']==0
    n,h,s,p,*_=rows['train'][-1];best=None;log=[]
    for reg,m in learn(rows['train'],balance_windows=True,horizon_input=True):
        m['entryVetoOnly']=np.array([1.])
        for cut in (.50,.55,.60,.68,.75,.82):
            for risk in (.2,.4,.6):
                m['policyLimits']=np.array([cut,risk,cut-.08]);k=n[np.argmax(predict(n,h,s,p,m))]
                g=grade(rows['validation'],m);log.append(dict(reg=reg,cut=cut,risk=risk,witness=k,**g))
                rank=(g['winningWindows'],g['signedGainM'],cut,-risk)
                if k=='proceed' and safe(g) and (best is None or rank>best[0]):best=rank,{a:t.copy() for a,t in m.items()},g
    rep['search']=log
    if best is None:rep['reason']='No fit corrected the physical student error while preserving measured validation decisions';write();return
    _,m,g=best;test=grade(rows['test'],m);rep.update(validation=g,independent=test)
    if not safe(test) or g['winningWindows']+test['winningWindows']<1:rep['reason']='No independently helpful learned decision without regression';write();return
    ck=out/'checkpoint';ck.mkdir(exist_ok=True)
    for f in parent.glob('*.safetensors'):shutil.copy2(f,ck/f.name)
    save_file({k:np.ascontiguousarray(v,'f8') for k,v in m.items()},str(ck/FILE),metadata={'schema':SCHEMA,'parent':sha(ck/WEIGHTS)})
    loaded=ManeuverAdapter(ck)
    for k,group in raw.items():
        for (names,hidden,state,prior,*_),sample in zip(group,rows[k],strict=True):
            np.testing.assert_allclose(loaded.predict(names,hidden,state,prior),predict(names,hidden,state,sample[3],m),rtol=0,atol=1e-9)
    rep.update(passed=True,verifiedAfterReload=sum(map(len,raw.values())));write()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ('root','timed','cams','navs','witness','original','fork','parent','cache','out'):p.add_argument(a,type=Path)
    run(**vars(p.parse_args()))
