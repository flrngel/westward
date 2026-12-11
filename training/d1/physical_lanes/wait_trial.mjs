import {laneTrial} from './return_trial.mjs';

// This evaluator is detached from D1. All arms restart with identical clocks,
// actors and wheel state. The same feedback controller drives the continuation.
export function waitTrials(sim,rr,job,mod34,vehicleSample,fork,base,fp,same,occupiedLane=0){
  const {routeSignalCrossings}=mod34;
  const horizon=job.returnSeconds ?? 90;
  if(![90,180].includes(horizon))throw Error('Unsupported physical return horizon');
  function roll(name,ticks){
      const car=sim.ego,start=sim.frame,events=[],aud=routeSignalCrossings(sim),contact=sim.safety.current.counts.contacts;
      const loc=rr.project(car.x,car.z,rr.index(job.station),-24,42);let here=loc,off=0;
      const marks=[],firstMark=25*(Math.floor(here.s/25)+1),bySecond={};
      const busState={lateral:car.sideSpeed,speed:car.speed};
      function measure(){
        here=rr.project(car.x,car.z,here.ix,-6,13);
        while(here.s>=firstMark+25*marks.length)marks.push((sim.frame-start)/60);
        if((sim.frame-start)%1800===0)bySecond[(sim.frame-start)/60]=here.s-loc.s;
      }
      for(let i=0;i<ticks;i++){
        const first=job.actions[name];let act=name==='archive'?job.tape[i]:{...first};
        if(i&&name!=='archive'&&name!=='yield'){
          const bus=vehicleSample(car,busState,0),v=Math.max(0,bus.wheelSpeedMps),target=job.wanted[name];
          const a=Math.max(-3.2,Math.min(3.55,(target-v)*(target>=5&&v<target?2.4:1.2)));
          const force=a+.92+.0024*v*v-9.81*Math.sin(bus.pitchDeg*Math.PI/180);
          act.throttle=Math.min(act.throttle,Math.max(0,force/(.92+4.8*Math.max(.18,1-v/54))));
          act.brake=Math.max(act.brake,Math.min(1,Math.max(0,-force/8.5)));
        }
        sim.command(act);
        for(let k=0;k<12&&!sim.disabled&&!sim.arrived;k++){sim.step(1/60);aud(events);off+=car.motion!=='road';}
        measure();
        if(name==='archive'&&Math.abs(car.odometer-job.odo[i])>1e-5)throw Error('Archived action/bus did not reproduce');
      }
      const bad=!!(off||car.collisions||sim.disabled||sim.safety.current.counts.contacts!==contact||events.some(e=>e.aspect==='red'));
      const span=occupiedLane?rr.span(here.s,occupiedLane):null;
      const offset=occupiedLane?Math.abs(here.side-occupiedLane*span[2]):here.dist;
      if(bad||offset>1.15||(occupiedLane&&span[1]<=here.s)||sim.arrived)return {bad,offset};
      let onward;const fn=sim.step,own=Object.hasOwn(sim,'step');
      try{
        sim.step=function(dt){const value=fn.call(sim,dt);if((sim.frame-start)%12===0)measure();return value};
        onward=laneTrial(sim,rr,here.s,occupiedLane,mod34,horizon-.2*ticks);
      }finally{if(own)sim.step=fn;else delete sim.step}
      return {bad,after:onward,frames:sim.frame-start,firstMark,milestones:marks,progressM:here.s-loc.s,at:bySecond,arrived:sim.arrived};
    }
    // Check the source action tape once without using its return as a training target.
    for(let i=0;i<8;i++){sim.command(job.tape[i]);for(let j=0;j<12&&!sim.disabled&&!sim.arrived;j++)sim.step(1/60);if(Math.abs(sim.ego.odometer-job.odo[i])>1e-5)throw Error('Divergent archival exposure');}fork.restore(base);if(fp()!==same)throw Error('Tape restore failed');
    const armNames=Object.keys(job.actions),runs={};
    for(const count of [2,8]){
      const both={};
      for(const key of count===2?armNames:armNames.toReversed()){
        both[key]=roll(key,count);fork.restore(base);if(fp()!==same)throw Error('Changed native wait source state');
      }
      runs[count]=both;
    }
  return runs;
}
