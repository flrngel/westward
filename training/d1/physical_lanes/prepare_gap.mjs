// Detached training experiment. The live policy cannot access physical traffic.
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
import {vehicleProfiles} from '../../../src/vehicle-contact.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';
import {recorder} from './snapshot.mjs';
import {road,trial} from './teacher_control.mjs';
import seeds from './demonstration_seeds.json' with {type:'json'};
import early from './early_lane_sites.json' with {type:'json'};
import {acceptedSeeds as sampled} from './opportunity_scout.mjs';
import incumbent from './incumbent_traffic.json' with {type:'json'};
const home=Object.values(incumbent).flat();
if(home.includes(61583)||new Set(home).size!==home.length)throw Error('Invalid incumbent training registry');
const original = Object.values(seeds).flat();
const fresh = [...early.train,...early.validation,...early.test,...sampled];
if(new Set([...original,...fresh]).size!==original.length+fresh.length||fresh.includes(61583))throw Error('Overlapping traffic assignments');
const names=['stay','shift','delayShift','easeStay','easeShift'];
export function compareGap(sim,trip,net,job){
  const {seed,frame,station,side}=job;
  if(!(original.includes(seed)||(job.study==='checkedLane'&&(fresh.includes(seed)||home.includes(seed))))||seed===61583||sim.initialSeed!==seed||
     sim.frame!==frame||![-1,1].includes(side)||sim.ego.collisions||sim.safety.current.counts.contacts||
     sim.disabled||sim.ego.motion!=='road')throw Error('Unregistered gap trial');
  const navigation=onboardItinerary(trip.route,trip.start,net);
  const rr=road(navigation,trip.start);
  const project=s=>rr.project(sim.ego.x,sim.ego.z,rr.index(s),-40,55);
  const origin=project(station),mod={vehicleProfiles,referenceGeometry,routeSignalCrossings};
  if(origin.dist>1||rr.span(origin.s,side)[1]-origin.s<65)return {excluded:'Outside occupied origin lane or insufficient legal lane length'};
  const op=recorder(sim),snap=op.snap();
  const fp=()=>JSON.stringify([sim.frame,sim.seed,sim.ego.x,sim.ego.z,sim.ego.yaw,sim.ego.speed,sim.ego.odometer,sim.safety.current.counts,sim.actors.map(b=>[b.id,b.x,b.z,b.yaw,b.speed,b.cruise])]);
  const initial=fp(),v=sim.ego.speed;
  const restore=()=>{op.restore(snap);if(fp()!==initial)throw Error('Incomplete gap-trial restore')};
  function run(name){
    const ease=name.startsWith('ease'),shift=name.endsWith('Shift')||name==='shift';
    const first=(ease||name==='delayShift')?4:0, check=(r,seconds)=>!r.invalid&&!r.collisions&&!r.contacts&&!r.red&&!r.off&&!r.disabled&&(r.frames===60*seconds||sim.arrived);
    const runPhase=(duration,lane,cap=Infinity)=>trial(sim,rr,project(prev).s,lane,mod,duration,0,true,null,0,cap);
    let prev=origin.s,mid=null,phase=null;
    // Label clocks belong to the detached evaluator; lane selection sees none of them.
    const markers=job.arrivalTimes?[...new Set([100,250,400,550,...navigation.lights
      .map(line=>Math.round(line+12-origin.s)).filter(d=>d>=45 && d<=600).slice(0,2)])].sort((a,b)=>a-b):[];
    const firstAt=markers.map(()=>null);
    const originalStep=sim.step,own=Object.hasOwn(sim,'step');
    try{
      sim.step=function(dt){const q=originalStep.call(sim,dt);if((sim.frame-frame)%12===0){prev=project(prev).s;if(sim.frame-frame===3600)mid=prev-origin.s;
        for(let i=0;i<markers.length;i++)if(firstAt[i]==null && prev-origin.s>=markers[i])firstAt[i]=(sim.frame-frame)/60;}return q;};
      if(first){phase=runPhase(first,0,ease?Math.max(.45,v-1.6):Infinity);if(!check(phase,first))return {ok:false,phase};}
      const end=runPhase(120-first,shift?side:0);
      return {...(job.arrivalTimes?{markers,firstAt}:{}),ok:check(end,120-first)&&(!shift||end.settled),mid:mid??(sim.arrived?prev-origin.s:null),endM:prev-origin.s,arrived:sim.arrived,elapsedS:(sim.frame-frame)/60,phase,end};
    }finally{if(own)sim.step=originalStep;else delete sim.step;restore();}
  }
  if(job.study==='checkedLane'){
    const order=['stay','shift'],arms=Object.fromEntries(order.map(n=>[n,run(n)]));
    for(const n of order.toReversed())if(JSON.stringify(run(n))!==JSON.stringify(arms[n]))throw Error('Non-reproducible lane comparison');
    return {seed,frame,side,start:origin.s,arms,repeated:true};
  }
  const arms=Object.fromEntries(names.map(n=>[n,run(n)]));
  const cand=arms.easeShift,controls=names.filter(n=>n!=='easeShift'&&arms[n].ok);
  const wins=cand.ok&&controls.includes('stay')&&controls.includes('easeStay')&&controls.every(n=>cand.mid-arms[n].mid>=10&&cand.endM-arms[n].endM>=20);
  if(wins||job.repeat){for(const n of names.toReversed())if(JSON.stringify(run(n))!==JSON.stringify(arms[n]))throw Error('Branch-order-dependent gap return');}
  return {seed,frame,start:origin.s,side,arms,wins:!!wins,repeated:!!(wins||job.repeat)};
}
