// Test legal rolling approaches upstream of measured training queues. No scored driver can call this.
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
import {vehicleProfiles} from '../../../src/vehicle-contact.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';
import {recorder} from './snapshot.mjs';
import {road,trial} from './teacher_control.mjs';
import seeds from './demonstration_seeds.json' with {type:'json'};

export function approach(sim,trip,net,seed,mph,seconds){
  if(![...seeds.train,...seeds.extraTrain].includes(seed)||seed!==sim.initialSeed||
     ![15,25,40].includes(mph)||seconds!==24||sim.disabled||sim.ego.collisions||
     sim.safety.current.counts.contacts||sim.ego.motion!=='road')throw Error('Expected a clean training approach');
  const nav=onboardItinerary(trip.route,trip.start,net),r=road(nav,trip.start);
  const s=r.project(sim.ego.x,sim.ego.z,r.index(r.p.at(-1)[0]-sim.remaining()),-90,90);
  const d=Math.sign(s.side),side=Math.abs(s.side)>1.8&&r.span(s.s,d)[1]>s.s+1?d:0;
  const fork=recorder(sim),snap=fork.snap(),controls=[];
  try{
    const q=trial(sim,r,s.s,side,{vehicleProfiles,referenceGeometry,routeSignalCrossings},seconds,0,true,controls,0,mph*.44704);
    const clean=!q.invalid&&!q.collisions&&!q.contacts&&!q.red&&!q.off&&!q.disabled&&q.frames===seconds*60;
    return {clean,controls:clean?controls:[],result:q,remainingM:sim.remaining(),frame:sim.frame};
  }finally{fork.restore(snap);}
}
