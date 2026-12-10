// Privileged offline data collection. A scored driver cannot construct this search.
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
import {vehicleProfiles} from '../../../src/vehicle-contact.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';
import {recorder} from './snapshot.mjs';
import {road,trial} from './teacher_control.mjs';

export function search(sim,trip,net,seed) {
  if(![8421,11003,17389,29443].includes(seed)||sim.initialSeed!==seed||
      sim.ego.collisions||sim.safety.current.counts.contacts||sim.disabled||sim.ego.motion!=='road')
    throw Error('Incomplete clean demonstration origin');
  const mods={vehicleProfiles,referenceGeometry,routeSignalCrossings};
  const nav=onboardItinerary(trip.route,trip.start,net),r=road(nav,trip.start),op=recorder(sim);
  const fingerprint=()=>JSON.stringify([sim.frame,sim.seed,sim.ego.x,sim.ego.z,sim.ego.yaw,sim.ego.speed,sim.ego.odometer,sim.remaining(),sim.safety.current.counts,sim.actors.map(a=>[a.id,a.x,a.z,a.yaw,a.speed])]);
  const base=op.snap(),hash=fingerprint();
  const station=r.project(sim.ego.x,sim.ego.z,r.index(nav.points.at(-1)[0]-sim.remaining()),-90,90).s;
  const start={s:station,frame:sim.frame,snap:base,hash,score:station,side:0,parent:null,controls:[]};
  let beam=[start],winner=start,cycles=0,done=false,attempts=0;
  const safe=q=>!q.invalid&&!q.collisions&&!q.contacts&&!q.disabled&&!q.red&&!q.off;
  function advance() {
    if(done)throw Error('Finished teacher search');
    const pool=[];
    try {
      for(const origin of beam) {
        op.restore(origin.snap);
        if(fingerprint()!==origin.hash)throw Error('Changed branch origin');
        const s=origin.s;const l=r.project(sim.ego.x,sim.ego.z,r.index(s),-40,50);
        const side=Math.sign(l.side),active=Math.abs(l.side)>1.8&&r.span(s,side)[1]>s+1?side:0;
        const slots=[0,...[-1,1].filter(n=>n===active||r.span(s,n)[1]-s>Math.max(68,sim.ego.speed*9))];
        const canWait=sim.ego.speed<9&&(r.turnAhead(s)<65||referenceGeometry(sim,{trafficOnly:true}).signals.some(a=>a.onRoute&&a.stopLine[1]>5&&a.stopLine[1]<60&&Math.abs(a.stopLine[0])<8));
        for(const n of slots)for(const mode of [...[0,1],...(active===n&&canWait?[3]:[])]) {
          let progress=s,ok=true,controls=[];
          const schedule=mode===3?[[3,2],[9,0]]:[[12,mode]];
          for(const [sec,m] of schedule) {
            if(sim.arrived)break;
            let q=trial(sim,r,progress,n,mods,sec,m,false,controls);
            if(schedule.length===1&&q.invalid==='reference left its legal lane'){
              op.restore(origin.snap);controls=[];q=trial(sim,r,progress,n,mods,sec,m,true,controls);
            }
            if(!safe(q)||(!sim.arrived&&q.frames!==sec*60)){ok=false;break;}
            progress+=q.progress;
          }
          attempts++;
          if(ok){
            const loc=r.project(sim.ego.x,sim.ego.z,r.index(progress),-9,18);
            pool.push({s:progress,frame:sim.frame,snap:op.snap(),hash:fingerprint(),side:Math.abs(loc.side)>1.6?Math.sign(loc.side):0,
                       score:progress+1.5*sim.ego.speed,arrived:sim.arrived,parent:origin,controls});
          }
          op.restore(origin.snap);
        }
      }
      if(!pool.length){done=true;return {done,why:'no safe continuation',cycles,seconds:winner.frame/60,station:winner.s};}
      pool.sort((a,b)=>Number(b.arrived)-Number(a.arrived)||b.score-a.score);
      beam=[];
      for(const width of [30,8,.8])for(const q of pool) {
        if(beam.length<5&&!beam.some(old=>old.hash===q.hash||old.side===q.side&&Math.abs(old.s-q.s)<width))beam.push(q);
      }
      winner=pool.toSorted((a,b)=>Number(b.arrived)-Number(a.arrived)||b.s-a.s)[0];cycles++;
      done=Boolean(winner.arrived);
      return {done,atGoal:done,cycles,seconds:winner.frame/60,station:winner.s,attempts};
    }finally{op.restore(base);if(fingerprint()!==hash)throw Error('Training search altered its origin');}
  }
  function result(){
    const tapes=[];let w=winner;while(w.parent){tapes.push(w.controls);w=w.parent;}
    return {controls:tapes.reverse().flat(),arrival:Boolean(winner.arrived),endFrame:winner.frame,sourceFrame:start.frame};
  }
  return {advance,result};
}
