// Offline counterfactual labels. The student gets the photographed state and never sees these futures.
import {trial} from './teacher_control.mjs';
export function recover(sim,road,job,mod,fork,snap,fingerprint,source){
  const e=sim.ego, side=job.originalSide||job.intendedSide, start=sim.frame;
  const sides=[job.originalSide,job.intendedSide], first=road.project(e.x,e.z,road.index(job.station),-24,40);
  if(![-1,1].includes(side)||new Set(sides).size!==2||!sides.includes(0)||!sides.includes(side))throw Error('Different adjacent lane pair required');
  function restore(base,hash){fork.restore(base);if(fingerprint()!==hash)throw Error('Recovery changed the source traffic');}
  // Each bumper corner must remain within the union of the two *legal* travel
  // lanes, even when the car is between their centre lines during a transition.
  const inside=(s,ix)=>{
    const sn=Math.sin(e.yaw),cs=Math.cos(e.yaw);
    for(const dx of [-.99,.99])for(const z of [-2.33,2.33]){
      const p=road.project(e.x+z*sn-dx*cs,e.z+z*cs+dx*sn,ix,-3,5),span=road.span(p.s,side);
      const pitch=span[2]||3.2,outer=span[1]>p.s?side*pitch:0;
      if(p.side<Math.min(0,outer)-pitch/2+.05||p.side>Math.max(0,outer)+pitch/2-.05)return false;
    }
    return true;
  };
  if(!inside(first.s,first.ix))return {excluded:'source body outside both legal lanes'};
  // Independently verify the archived controls before using a simulated alternative.
  for(let i=0;i<8;i++){
    sim.command(job.tape[i]);for(let j=0;j<12&&!sim.disabled&&!sim.arrived;j++)sim.step(1/60);
    if(Math.abs(e.odometer-job.odo[i])>1e-5)throw Error('Archived recovery does not reproduce');
  }
  restore(snap,source);
  const horizon=90, mark=25*(Math.floor(first.s/25)+1);
  function arm(key,count){
    const events=[],audit=mod.routeSignalCrossings(sim),contacts=sim.safety.current.counts.contacts;
    let p=first,off=0;const marks=[];
    const record=()=>{p=road.project(e.x,e.z,p.ix,-6,13);while(p.s>=mark+25*marks.length)marks.push((sim.frame-start)/60);};
    for(let k=0;k<count;k++){
      sim.command(job.actions[key]);for(let j=0;j<12&&!sim.disabled&&!sim.arrived;j++){
        sim.step(1/60);audit(events);if(e.motion!=='road'||!inside(p.s,p.ix))off++;
      }record();
    }
    if(e.collisions||sim.safety.current.counts.contacts!==contacts||events.some(x=>x.aspect==='red')||off||sim.disabled)return {bad:true};
    const anchor=fork.snap(),hash=fingerprint(),initial=p,found=[];
    for(const dest of sides){
      p=initial;const prefix=marks.length;const fn=sim.step,own=Object.hasOwn(sim,'step');
      try{
        sim.step=function(dt){const value=fn.call(sim,dt);if((sim.frame-start)%12===0)record();return value;};
        const onward=trial(sim,road,p.s,dest,mod,horizon-count*.2,0,true);
        const valid=!onward.invalid&&!onward.contacts&&!onward.collisions&&!onward.off&&!onward.disabled&&!onward.red&&
          (sim.arrived||sim.frame-start===60*horizon)&&onward.settled;
        if(valid)found.push({bad:false,after:onward,frames:sim.frame-start,firstMark:mark,milestones:[...marks],progressM:p.s-first.s,arrived:sim.arrived,destination:dest});
      }finally{
        if(own)sim.step=fn;else delete sim.step;restore(anchor,hash);marks.length=prefix;
      }
    }
    // Same finite, physically realized continuation search for both first actions.
    return found.sort((a,b)=>Number(b.arrived)-Number(a.arrived)||b.progressM-a.progressM||a.frames-b.frames)[0]||{bad:true,noCleanContinuation:true};
  }
  const runs={};for(const k of [2,8]){
    const out={};for(const n of ['yield','abort_change']){out[n]=arm(n,k);restore(snap,source);}
    for(const n of ['abort_change','yield']){const repeated=arm(n,k);restore(snap,source);
      if(JSON.stringify(repeated)!==JSON.stringify(out[n]))throw Error('Branch order changed the recovery return');}
    runs[k]=out;
  }return {runs,repeated:true};
}
