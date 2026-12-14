// Training only. Both controllers start at the same real native D1 exposure.
// Ground truth is used by the detached tutor and evaluator, never in the driver.
import {laneTrial} from './return_trial.mjs';

export function studentTeacher(sim, rr, job, mod, tutor) {
  if (job.tape.length !== 15 || job.continuationSeconds !== 42) throw Error('Unexpected student trajectory length');
  const car=sim.ego, sx=car.x,sz=car.z,yaw=car.yaw,contacts=sim.safety.current.counts.contacts;
  const frame=sim.frame, crossings=[],arc=[],audit=mod.routeSignalCrossings(sim);
  const step=sim.step,command=sim.command,hadStep=Object.hasOwn(sim,'step'),hadCommand=Object.hasOwn(sim,'command');
  let first=null,off=0,prefix=null;
  let point=rr.project(car.x,car.z,rr.index(job.station),-30,70);
  const originStationM=point.s, firstMark=(1+Math.floor(point.s/25))*25, milestones=[];
  function measure(){
    point=rr.project(car.x,car.z,point.ix,-7,12);
    while(point.s>=firstMark+25*milestones.length)milestones.push((sim.frame-frame)/60);
  }
  try {
    sim.command=function(action){first??={...action};return command.call(sim,action)};
    sim.step=function(dt){
      const ret=step.call(sim,dt);audit(crossings);off+=car.motion!=='road';
      if((sim.frame-frame)%12===0){
        measure();
        const dx=car.x-sx,dz=car.z-sz;
        arc.push([dz*Math.sin(yaw)-dx*Math.cos(yaw),dx*Math.sin(yaw)+dz*Math.cos(yaw),car.speed]);
      }
      return ret;
    };
    if(tutor) prefix=laneTrial(sim,rr,job.station,0,mod,3);
    else {
      for(const action of job.tape){
        sim.command(action);
        for(let k=0;k<12&&!sim.disabled&&!sim.arrived;k++)sim.step(1/60);
      }
      if(Math.abs(car.odometer-job.end)>1e-5) throw Error('Student trajectory did not reproduce its endpoint');
    }
  }finally{
    if(hadStep)sim.step=step;else delete sim.step;
    if(hadCommand)sim.command=command;else delete sim.command;
  }
  const preUnsafe=!!(off||sim.disabled||car.collisions||sim.safety.current.counts.contacts!==contacts||crossings.some(q=>q.aspect==='red'));
  const at=rr.project(car.x,car.z,rr.index(job.station),-30,70);
  let onward=null;
  if(!preUnsafe&&!prefix?.invalid&&arc.length===15&&at.dist<=1.1){
    try {
      sim.step=function(dt){const ret=step.call(sim,dt);if((sim.frame-frame)%12===0)measure();return ret;};
      onward=laneTrial(sim,rr,at.s,0,mod,job.continuationSeconds);
    } finally {if(hadStep)sim.step=step;else delete sim.step;}
  }
  return {first,arc,preUnsafe,onward,prefix,originStationM,firstMark,milestones,endStationM:point.s,atGoal:sim.arrived};
}
