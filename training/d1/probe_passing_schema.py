"""Isolate what a truthful pre-entry navigation description changes in a frozen native D1 answer."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from check_focus import frozen_model
from local_fit import capture,infer
from drivers.local_vision.maneuver_head import ManeuverAdapter
from demonstration_seeds import splits


def run(prefix,witness,parent,out):
    case=json.loads((witness/'case.json').read_text());i=case['input'];ref=None
    if i['seed'] not in splits(True)['train']:raise ValueError('Use a training fork')
    for l in prefix.with_suffix('.jsonl').open():
        r=json.loads(l)
        if r['observationFrame']==i['frame']:ref=r;break
    if not ref or ref['modelViewSHA256']!=i['pixels'] or ref['operator']['trafficSeed']!=i['seed'] or i['menu']!=list(ref['modelInput']['feasiblePaths']):raise ValueError('Different physical model decision')
    original=copy.deepcopy(i);original.update(state=ref['modelInput'],query=ref['modelQuery']);n=tuple(i['menu']);base=ManeuverAdapter(parent);model=frozen_model();rows={}
    with capture(model.engine) as slot:
        for tag,q in [('original',original),('horizon',i)]:
            a=infer(model,witness,q);p=base.predict(n,slot['hidden'],q['state'],np.asarray([a['probabilities'][k] for k in n]))
            rows[tag]=dict(choice=n[int(np.argmax(p))],probabilities=dict(zip(n,map(float,p),strict=True)))
    if rows['original']['choice']!=ref['decisionInterval']['maneuver']:raise ValueError("Frozen original action did not reproduce")
    rep=dict(frame=i['frame'],seed=i['seed'],sameImage=i['pixels'],sameMenu=n,onlyInputChanged=True,
             native=rows,changed=rows['original']['choice']!=rows['horizon']['choice'])
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(rep,indent=2));print(rep,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('prefix','witness','parent','out'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
