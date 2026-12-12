// Training-only first-arrival labels from a real native decision with both physically executable arms.
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
import {vehicleProfiles} from '../../../src/vehicle-contact.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';
import {recorder} from './snapshot.mjs';
import {road,trial} from './teacher_control.mjs';
import {decisionTrial} from './decision_trial.mjs';
const allowed=[11003,152009,439031,481091,367021];
const cache=new WeakMap();
export function measure(sim,trip,net,j){
 if(!allowed.includes(j.seed)||j.seed!==sim.initialSeed||j.frame!==sim.frame||sim.ego.collisions||sim.disabled||sim.safety.current.counts.contacts)throw Error('Unmatched native option origin');
 let rr=cache.get(sim);if(!rr||rr.route!==trip.route){rr={route:trip.route,r:road(onboardItinerary(trip.route,trip.start,net),trip.start)};cache.set(sim,rr);}rr=rr.r;
 const op=recorder(sim),base=op.snap(),mods={vehicleProfiles,referenceGeometry,routeSignalCrossings},origin=rr.project(sim.ego.x,sim.ego.z,rr.index(j.station),-28,65);
 if(Math.abs(origin.side)>1.35||Math.abs(origin.s-j.station)>6)return {excluded:'different physical through lane'};
 const rc=()=>JSON.stringify([sim.frame,sim.seed,sim.remaining(),sim.ego.x,sim.ego.y,sim.ego.z,sim.ego.yaw,sim.ego.speed,sim.ego.odometer,sim.ego.collisions,sim.safety.current.counts,sim.actors.map(a=>[a.id,a.x,a.z,a.yaw,a.speed,a.cruise])]);const start=rc();
 const restore=()=>{op.restore(base);if(rc()!==start)throw Error('Unrestored physical option origin')};
 // A faster approach may still be braking at 3.2 seconds. Remeasure both
 // arms to rest without altering the first action or the continuation clock.
 const terminalTicks=j.terminalTicks??16;
 if(![16,26].includes(terminalTicks))throw Error('Invalid stopping horizon');
 const markers=[40,100,160,240];function arm(go){
  let proof;try{proof=decisionTrial(sim,rr,{...j,holdTicks:4,terminalTicks},go,mods);}finally{restore();}
  const times=markers.map(()=>null);let idx=origin.ix,previous=origin.s;const actual=sim.step,own=Object.hasOwn(sim,'step');
  try{
   sim.step=function(dt){const v=actual.call(sim,dt);if((sim.frame-j.frame)%12===0){const p=rr.project(sim.ego.x,sim.ego.z,idx,-8,16);idx=p.ix;previous=p.s;for(let i=0;i<markers.length;i++)if(times[i]===null&&p.s-origin.s>=markers[i])times[i]=(sim.frame-j.frame)/60;}return v};
   const prefix=decisionTrial(sim,rr,{...j,holdTicks:4,terminalTicks:0},go,mods);
   const onward=prefix.frames===48&&!prefix.off&&!prefix.red&&!prefix.contacts&&!prefix.collisions&&!prefix.disabled?trial(sim,rr,previous,0,mods,48,0,true):null;
   return {proof,prefix,onward,times,progress:previous-origin.s,arrived:sim.arrived};
  }finally{if(own)sim.step=actual;else delete sim.step;restore();}
 }
 const hold=arm(false),move=arm(true);
 if(JSON.stringify(move)!==JSON.stringify(arm(true))||JSON.stringify(hold)!==JSON.stringify(arm(false)))throw Error('Different repeated first-arrival clocks');
 return {hold,move,repeated:true,markers,frame:j.frame,...(terminalTicks===26?{terminalTicks}:{})};
}
