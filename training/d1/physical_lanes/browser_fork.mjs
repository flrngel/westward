// The detached operator measures two futures after recording the driver's camera and onboard state.
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
import {vehicleProfiles} from '../../../src/vehicle-contact.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';
import {recorder} from './snapshot.mjs';
import {road} from './reference_follower.mjs';
import {laneTrial} from './return_trial.mjs';
export function compare(sim,trip,net,side,approximateStation,reverse=false,seconds=65,lift=false) {
  if(![65,180].includes(seconds))throw Error('Unregistered lane trial duration');
  if((lift?side!==0:![-1,1].includes(side))||!Number.isFinite(approximateStation))throw Error('Invalid lane trial');
  const rr=road(onboardItinerary(trip.route,trip.start,net),trip.start);
  const c=rr.project(sim.ego.x,sim.ego.z,rr.index(approximateStation),-50,65);
  const fingerprint=()=>JSON.stringify([sim.frame,sim.seed,sim.routeRevision,sim.routeIndex,sim.remaining(),[sim.ego.x,sim.ego.y,sim.ego.z,sim.ego.yaw,sim.ego.speed,sim.ego.odometer,sim.ego.wheelDeg,sim.ego.pitch,sim.ego.collisions],sim.safety.current.counts,
    sim.actors.map(a=>[a.id,a.kind,a.x,a.y,a.z,a.yaw,a.speed,a.cruise])]);
  const op=recorder(sim),base=op.snap(),initial=fingerprint(),mods={referenceGeometry,routeSignalCrossings,vehicleProfiles};
  const results={};
  const arms=lift?[['keep',0],['lift',0]]:[['keep',0],['shift',side]];
  for(const [arm,choice] of reverse?arms.reverse():arms) {
    try{results[arm]=laneTrial(sim,rr,c.s,choice,mods,seconds,arm==='lift');}
    finally{op.restore(base);if(fingerprint()!==initial)throw Error('Lane fork did not restore physical traffic');}
  }
  return {frame:sim.frame,station:c.s,...results};
}

// Offline tail for a recorded D1 choice. The caller restores the original
// decision snapshot before replaying the next arm.
export function continueStraight(sim,trip,net) {
  const mods={referenceGeometry,routeSignalCrossings,vehicleProfiles};
  const rr=road(onboardItinerary(trip.route,trip.start,net),trip.start);
  const approx=rr.p.at(-1)[0]-sim.remaining();
  const c=rr.project(sim.ego.x,sim.ego.z,rr.index(approx),-70,70);
  if (c.dist>1.25) return {invalid:'continuation begins outside the itinerary lane'};
  return laneTrial(sim,rr,c.s,0,mods,180,false,true);
}
