// Use physical traffic solely to choose when to spend the training camera budget.
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
import {vehicleProfiles} from '../../../src/vehicle-contact.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';
import {recorder} from './snapshot.mjs';
import {road,trial} from './teacher_control.mjs';
import registry from './opportunity_sites.json' with {type:'json'};
import shortRuns from './passing_horizon_sites.json' with {type:'json'};
const originalSeeds=[...registry.train,...registry.validation,...registry.test];
const newSeeds=[...shortRuns.train,...shortRuns.validation,...shortRuns.test];
export const acceptedSeeds=[...originalSeeds,...newSeeds];
if(acceptedSeeds.includes(61583)||new Set(acceptedSeeds).size!==acceptedSeeds.length)throw Error('Overlapping opportunity population');

export function scout(sim,trip,net,{seed,index,station,mode}){
  const short=newSeeds.includes(seed),cfg=short?shortRuns:registry,site=cfg.sites[index];
  if(!acceptedSeeds.includes(seed)||sim.initialSeed!==seed||sim.frame||!site||site[0]!==station||
     !['entry','return'].includes(mode))throw Error('Unregistered sampled traffic');
  const rr=road(onboardItinerary(trip.route,trip.start,net),trip.start),side=site[1],op=recorder(sim),initial=op.snap();
  const fingerprint=()=>JSON.stringify([sim.frame,sim.seed,sim.ego.x,sim.ego.z,sim.ego.yaw,sim.ego.speed,sim.ego.odometer,
    sim.safety.current.counts,sim.actors.map(a=>[a.id,a.x,a.z,a.yaw,a.speed,a.cruise])]);
  const before=fingerprint(),byFrame=new Map(),tape=[],windows=[];
  const origin=rr.project(sim.ego.x,sim.ego.z,0,-5,15),span=rr.span(origin.s,side);
  if(span[1]-origin.s<100 && !(short && mode==="entry" && [15,30,45,60,75].some(d=>rr.span(origin.s+d,side)[1]-(origin.s+d)>95)))throw Error('Navigation does not permit the registered initial travel lane');
  const step=sim.step,own=Object.hasOwn(sim,'step');let prev=origin.s;
  let outcome;
  try{
    sim.step=function(dt){
      const val=step.call(sim,dt);if(sim.frame%12!==0)return val;
      const k=sim.frame/12,p=rr.project(sim.ego.x,sim.ego.z,rr.index(prev),-35,80);prev=p.s;
      const last=windows.at(-1),inside=last&&k>=last.at-18&&k<=last.at+25;
      if(inside)byFrame.set(sim.frame,fingerprint());
      if(k<22||k>cfg.seconds*5-26||windows.length>=cfg.maximumWindows||(last&&k-last.at<110)||k%4)return val;
      if(sim.ego.speed<1.5||sim.ego.speed>19||sim.disabled||sim.safety.current.counts.contacts||sim.ego.motion!=='road')return val;
      const bs=rr.span(p.s,side),width=bs[2],current=mode==='entry'?0:side*width,receiver=mode==='entry'?side*width:0;
      if(Math.abs(p.side-current)>.8||bs[1]-p.s<Math.max(38,3.5*sim.ego.speed)||rr.turnAhead(p.s)<75)return val;
      const near={a:[],b:[]};
      for(const car of sim.actors){
        if(!vehicleProfiles[car.kind]||Math.abs(car.y-sim.ego.y)>3.3||Math.hypot(car.x-sim.ego.x,car.z-sim.ego.z)>68)continue;
        const b=rr.project(car.x,car.z,p.ix,-30,85),angle=b.yaw-car.yaw;
        if(Math.cos(angle)<.8)continue;
        const z=b.s-p.s,l=vehicleProfiles[car.kind].length/2+2.33;
        for(const [lane,pos] of [['a',current],['b',receiver]])if(Math.abs(b.side-pos)<1.38)near[lane].push([z,l,Math.max(0,car.speed||0)]);
      }
      const fronts=xs=>xs.filter(a=>a[0]>0).sort((a,b)=>a[0]-b[0])[0];
      const a=fronts(near.a),b=fronts(near.b);
      if(mode==='entry'&&(!a||a[0]-a[1]<6||a[0]-a[1]>48))return val;
      // A return may also be appropriate before lane termination with no visible leading car.
      if(mode==='return'&&!a&&!b&&bs[1]-p.s>165)return val;
      if(near.b.some(([z,l,v])=>z<=0&&-z-l<4+.55*v+Math.max(0,(v*v-sim.ego.speed**2)/7.6)))return val;
      windows.push({at:k,mode,side});byFrame.set(sim.frame,fingerprint());
      return val;
    };
    outcome=trial(sim,rr,origin.s,mode==='entry'?0:side,{vehicleProfiles,referenceGeometry,routeSignalCrossings},
      cfg.seconds,0,true,tape);
  }finally{
    if(own)sim.step=step;else delete sim.step;
    op.restore(initial);if(fingerprint()!==before)throw Error('Population search damaged the start state');
  }
  // Only sources free of contact, red crossing and invalid lane tracking before the measured instant.
  // A later violation may never label an earlier state as a safe future.
  if(outcome.invalid||outcome.contacts||outcome.collisions||outcome.red||outcome.off||outcome.disabled)windows.length=0;
  return {
    info:{controls:tape,windows,initialSpanM:span[1]-origin.s,sourceValid:!outcome.invalid&&!outcome.contacts&&!outcome.collisions&&!outcome.red&&!outcome.off&&!outcome.disabled},
    verify(frame){const saved=byFrame.get(frame);if(!saved||saved!==fingerprint())throw Error('Different physical training source at '+frame);return true;}
  };
}
