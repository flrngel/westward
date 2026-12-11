// Detached physical labels for photographed teacher decisions. No production policy imports this file.
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
import {vehicleProfiles} from '../../../src/vehicle-contact.js';
import {vehicleSample} from '../../../src/vehicle-sensors.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';
import {recorder} from './snapshot.mjs';
import {road} from './reference_follower.mjs';
import {road as steeringRoad} from './teacher_control.mjs';
import {recover} from './recovery_trials.mjs';
import {waitTrials} from './wait_trial.mjs';
import seeds from './demonstration_seeds.json' with {type:'json'};

export function measure(sim,trip,net,job){
  if(job.type!=='teacher_wait'||sim.frame!==job.frame||job.seed===61583||job.seed!==sim.initialSeed||
      !Object.values(seeds).flat().includes(job.seed)||sim.ego.motion!=='road'||sim.ego.collisions||sim.disabled||
      sim.safety.current.counts.contacts||!job.actions.yield||Object.keys(job.actions).length<2){
    throw Error('Expected a clean independent photographed queue');
  }
  const rr=(job.recoveryStudy?steeringRoad:road)(onboardItinerary(trip.route,trip.start,net),trip.start),fork=recorder(sim),snap=fork.snap();
  const fp=()=>JSON.stringify([sim.frame,sim.seed,sim.ego.x,sim.ego.z,sim.ego.yaw,sim.ego.speed,sim.ego.odometer,sim.safety.current.counts,
    sim.actors.map(a=>[a.id,a.kind,a.x,a.z,a.y,a.yaw,a.speed,a.cruise])]);
  const original=fp(),e=sim.ego,l=rr.project(e.x,e.z,rr.index(job.station),-24,42);
  // Keep the already occupied legal lane for both physical branches.
  // Unsettled or unsupported transfers provide no longitudinal training target.
  const side=Math.sign(l.side),span=side?rr.span(l.s,side):null;
  const occupied=span && span[1]>l.s && Math.abs(l.side-side*span[2])<.8 ? side : 0;
  try{if(job.recoveryStudy)return recover(sim,rr,job,{referenceGeometry,routeSignalCrossings,vehicleProfiles},fork,snap,fp,original);
    return waitTrials(sim,rr,job,{referenceGeometry,routeSignalCrossings,vehicleProfiles},vehicleSample,fork,snap,fp,original,occupied)}
  finally{fork.restore(snap);if(fp()!==original)throw Error('Failed to recover the teacher traffic after labeling')}
}
