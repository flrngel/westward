"""Recover D1's actual two-minute pass/continue comparisons, using recorded sensor data for every input."""
import copy,json
from pathlib import Path
from zipfile import ZipFile
from build import view
from demonstration_seeds import splits
from grade_short_pass_drives import identity
from drivers.local_vision.passing_horizon import describe
from drivers.local_vision.sensor_harness import RouteEstimate

def measured(source,fork,nav,parent,photos):
    rr=json.loads(source.with_suffix('.result.json').read_text());sr=json.loads((fork/'stay.result.json').read_text());seed=rr['seed'];fr=sr['startFrame']
    if seed not in splits(True)['train'] or rr['startFrame'] or rr.get('branchedFrom') or rr.get('initialAlternative') or not sr['exactCounterfactual'] or rr['policyRevision']!=identity(parent) or any(rr[k]!=sr[k] for k in ('seed','routeIndex','controlHz','instrumentHz','trafficDensity','cameraRuntime','decisionInputSchema','policyRevision')):raise ValueError('Different native source drivers or environments')
    if rr['trafficDensity']!='moderate' or rr['routeIndex']!=2 or rr['controlHz']!=5 or rr['instrumentHz']!=60:raise ValueError('Unexpected native road')
    starts=[];arms={};origin=None
    for n,file in enumerate((source.with_suffix('.jsonl'),fork/'stay.jsonl')):
        values=[];calls=0;first=None
        for l in file.open():
            q=json.loads(l);f=q['observationFrame'];op=q['operator'];d=q['decisionInterval']
            if n==0 and f==fr-12:origin=op['remainingM']
            if f<fr:continue
            if f>=fr+7200:break
            if f!=fr+12*len(values) or op['frame']!=f+12 or op['trafficSeed']!=seed or op['disabled'] or op['motion']!='road' or op['collisions'] or op['contacts']['contacts'] or op['contacts']['peopleHit'] or any(e['aspect']=='red' for e in op.get('signalCrossings',[])):raise ValueError('Unsafe or discontinuous native action target')
            if f==fr:
                first=q;choice=d['maneuver'];seq=d['sequence']
                if n and choice!=sr['initialAlternative']:raise ValueError('Wrong fork action')
                if not n and not d['modelCalled']:raise ValueError('Parent did not make this choice')
                starts.append((q['inputSHA256'],q['modelViewSHA256'],q['modelInput'],q['modelQuery'],q['samples']))
            if (d['authority']=='experiment')!=(n==1 and d['sequence']==seq):raise ValueError('Unexpected intervention')
            if d['authority']=='guard' and list(q['modelInput']['feasiblePaths'])!=['yield']:raise ValueError('Discretionary guard')
            if any(op['actualCommand'][k]!=v for k,v in q['command'].items()):raise ValueError('Unapplied command')
            calls+=int(d['modelCalled']);values.append(op['remainingM'])
        if len(values)!=600 or not calls or origin is None or not first:raise ValueError('Incomplete two-minute evidence')
        if n==0:ref=first
        if choice in arms:raise ValueError('Identical choices')
        arms[choice]=dict(valid=True,incident=False,mid=origin-values[299],end=origin-values[-1],elapsedS=120,modelCalls=calls)
    if starts[0]!=starts[1] or len(arms)!=2 or 'proceed' not in arms:raise ValueError('Unmatched native start')
    name=next(n for n in arms if n!='proceed')
    if name not in ('change_left','change_right'):raise ValueError('Not a native pass')
    with ZipFile(source.with_suffix('.inputs.zip')) as archive:png=view(ref,archive.read(f'{fr:07d}.jpg'))
    s=copy.deepcopy(ref['modelInput']);q=copy.deepcopy(ref['modelQuery']);plans={p['name']:p for p in ref['roadScene']['plans'] if p['allowed']}
    route=RouteEstimate(json.loads(nav.read_text()));route.station=ref['observation']['routeEstimate']['stationM']
    if rr["decisionInputSchema"]=="road":
        if describe(s,q,plans,route)<1:raise ValueError("Unobserved passing-lane description")
    elif rr["decisionInputSchema"]!="road-lane-horizon":raise ValueError("Unknown native continuation policy")
    if "passingLane" not in s["feasiblePaths"][name]:raise ValueError("Missing measured passing lane")
    photos.mkdir(parents=True,exist_ok=True);p=photos/f'{seed}-{fr}.png';p.write_bytes(png)
    win=arms[name];stay=arms['proceed'];diff=[win[k]-stay[k] for k in ('mid','end')]
    item=dict(seed=seed,section=-fr-1,frame=fr,state=s,query=q,menu=list(s['feasiblePaths']),image='native/'+p.name,pixels=ref['modelViewSHA256'])
    return dict(input=item,target=dict(arms={name:dict(shift=win,keep=stay,delta=diff[1],earlierSignedM=diff[0])})),dict(seed=seed,frame=fr,passChoice=name,relativeProgressM=diff,sourceModelCalls=[stay['modelCalls'],win['modelCalls']],passingLane=s['feasiblePaths'][name]['passingLane'])


def independent_pairs(root,parent,media,*,scout=None):
    from PIL import Image
    import hashlib
    from teacher_queue_returns import sha
    from pass_scout_sets import seeds as scout_seeds
    name = "native-left-pairs" if scout else "native-pairs"
    if scout and (scout/"traffic.json").is_file():name+="-extended"
    link=media/name
    if not link.exists():
        link.symlink_to(root.resolve(),target_is_directory=True)
    if link.resolve()!=root.resolve():
        raise ValueError("Different native-pair photographs")
    for seed in (scout_seeds(scout) if scout else splits(True)["train"]):
        folder=root/str(seed);r=json.loads((folder/"receipt.json").read_text())
        if r["seed"]!=seed or r["revision"]!=identity(parent):
            raise ValueError("Different paired driver or traffic")
        if scout:
            folder_s = scout/str(seed)
            origin = json.loads((folder_s/"receipt.json").read_text())
            if origin["seed"] != seed or r["scout"] != origin["tape"] or origin["tape"] != sha(folder_s/"scout.jsonl.gz") or origin["site"] != r["site"]:
                raise ValueError("Different independent left-pass placement")
        if not r["valid"]:
            continue
        case=folder/"example.json";q=json.loads(case.read_text());i=q["input"];fr,side=r["site"]
        if (sha(case)!=r["example"] or i["frame"]!=fr or i["seed"]!=seed or i["section"]!=-fr-1
                or i["image"]!=f"{seed}/image.png" or set(q["target"]["arms"])!={side}):
            raise ValueError("Different supervised native episode")
        with Image.open(root/i["image"]) as im:
            if hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()!=i["pixels"]:
                raise ValueError("Different native input image")
        b=q["target"]["arms"][side];d=[b["shift"][k]-b["keep"][k] for k in ("mid","end")]
        if (d!=r["pairedGainM"] or b["keep"]!=r["outcomes"]["proceed"] or b["shift"]!=r["outcomes"][side]
                or any(not v["valid"] or v["incident"] or v["elapsedS"]!=120 or v["calls"]<2 for v in r["outcomes"].values())
                or {sha(folder/(a+".jsonl")) for a in ("reference","alternative")}!={v["log"] for v in r["outcomes"].values()}):
            raise ValueError("Unverified physical return or D1 continuation")
        i["image"]=name+"/"+i["image"]
        yield q,dict(seed=seed,frame=fr,passChoice=side,relativeProgressM=d,placement="independent camera through-action scout" if scout else "independent demonstration prefix")
