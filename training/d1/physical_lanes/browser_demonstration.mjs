// Privileged offline data collection. A scored driver cannot construct this search.
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
import {vehicleProfiles} from '../../../src/vehicle-contact.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';
import {recorder} from './snapshot.mjs';
import {road,trial} from './teacher_control.mjs';
import {rankSecondMerge} from './teacher_second_merge.mjs';
import {rankWithContinuation} from './teacher_lookahead.mjs';

import registry from './demonstration_seeds.json' with {type:'json'};
const allowed = new Set(Object.values(registry).flat());
if(allowed.has(61583)||allowed.size!==Object.values(registry).flat().length)throw Error('Invalid independent demonstration splits');

export function search(sim,trip,net,seed,mode=false) {
  const previewSeconds=typeof mode==='number'?mode:0;
  const lookahead=typeof mode==='number'?false:mode;
  if(![0,24,36].includes(previewSeconds))throw Error('Unsupported preview duration');
  if(!allowed.has(seed)||sim.initialSeed!==seed||
      sim.ego.collisions||sim.safety.current.counts.contacts||sim.disabled||sim.ego.motion!=='road')
    throw Error('Incomplete clean demonstration origin');
  const queueOptions=lookahead==="queueOptions";
  const mods={vehicleProfiles,referenceGeometry,routeSignalCrossings};
  const nav=onboardItinerary(trip.route,trip.start,net),r=road(nav,trip.start),op=recorder(sim);
  const fingerprint=()=>JSON.stringify([sim.frame,sim.seed,sim.ego.x,sim.ego.z,sim.ego.yaw,sim.ego.speed,sim.ego.odometer,sim.remaining(),sim.safety.current.counts,sim.actors.map(a=>[a.id,a.x,a.z,a.yaw,a.speed])]);
  const base=op.snap(),hash=fingerprint();
  const station=r.project(sim.ego.x,sim.ego.z,r.index(nav.points.at(-1)[0]-sim.remaining()),-90,90).s;
  const start={s:station,speed:sim.ego.speed,frame:sim.frame,snap:base,hash,score:station,side:0,parent:null,controls:[]};
  let beam=[start],winner=start,cycles=0,done=false,attempts=0,lastAdvance=sim.frame,bestStation=station;
  const reasons={};
  const safe=q=>!q.invalid&&!q.collisions&&!q.contacts&&!q.disabled&&!q.red&&!q.off;
  // Preview how a real queue responds before preferring the initially faster
  // lane. Discard preview controls and restore the candidate after each arm.
  function preview(node) {
    if(!previewSeconds||node.arrived||r.turnAhead(node.s)<52)return 0;
    const slots=[node.side,...(node.side ? [0] : [])];
    if(!node.side&&![-1,1].some(side=>r.span(node.s,side)[1]>node.s+68))return 0;
    let best=0;
    try{
      for(const slot of slots){
        op.restore(node.snap);
        let station=node.s,full=true;
        for(let t=0;t<previewSeconds&&!sim.arrived;t+=12){
          const q=trial(sim,r,station,slot,mods,12,0);
          if(!safe(q)||(!sim.arrived&&q.frames!==720)){full=false;break;}
          station+=q.progress;
        }
        best=Math.max(best,station-node.s+(full?1.5*sim.ego.speed:0));
      }
      return .65*best;
    }finally{op.restore(node.snap);if(fingerprint()!==node.hash)throw Error('Queue preview changed its pre-control origin');}
  }
  function advance() {
    if(done)throw Error('Finished teacher search');
    const pool=[];
    // Re-evaluate the steering and braking choices within a turn, before a
    // full twelve-second commitment would run past the receiving lane.
    // The next long rollout can enter the turn before the old fixed distance
    // threshold is sampled. Split it while there is still room to brake.
    const nearTurn=beam.some(v=>r.turnAhead(v.s)<Math.max(42,12*Math.max(0,v.speed)+v.speed**2/(2*3.2)+8));
    const horizon=nearTurn?4:12;
    try {
      for(const origin of beam) {
        op.restore(origin.snap);
        if(fingerprint()!==origin.hash)throw Error('Changed branch origin');
        const s=origin.s;const l=r.project(sim.ego.x,sim.ego.z,r.index(s),-40,50);
        const side=Math.sign(l.side),active=Math.abs(l.side)>1.8&&r.span(s,side)[1]>s+1?side:0;
        const slots=[0,...[-1,1].filter(n=>n===active||r.span(s,n)[1]-s>Math.max(68,sim.ego.speed*9))];
        const canWait=sim.ego.speed<9&&(r.turnAhead(s)<65||referenceGeometry(sim,{trafficOnly:true}).signals.some(a=>a.onRoute&&a.stopLine[1]>5&&a.stopLine[1]<60&&Math.abs(a.stopLine[0])<8));
        for(const n of slots)for(const mode of [...[0,1],...(active===n&&canWait?[3,2]:[]),...(nearTurn&&n===0?[4,5,6]:[]),...(queueOptions&&!nearTurn&&n!==active?[7,8]:[]),...(queueOptions&&!nearTurn&&n===active&&origin.speed<10?[9]:[])]) {
          let progress=s,ok=true,controls=[];
          const schedule=mode===7?[[2.4,0,active,0],[horizon-2.4,0,n,0]]:
            mode===8?[[4,0,active,2.2],[horizon-4,0,n,0]]:
            mode===9?[[horizon,0,n,2.2]]:mode===3?[[1,2],[horizon-1,0]]:[[horizon,mode>3?0:mode]];
          const bias=mode===4?-.46:mode===5?.46:0;
          const turningMode=mode>=4&&mode<=6;
          const turnPace=turningMode?3.2:Infinity;
          for(const [sec,m,stageSide=n,queueSpace=0] of schedule) {
            if(sim.arrived)break;
            let q=trial(sim,r,progress,stageSide,mods,sec,m,turningMode,controls,bias,turnPace,queueSpace);
            if(schedule.length===1&&mode<2&&!safe(q)&&nearTurn){
              op.restore(origin.snap);controls=[];q=trial(sim,r,progress,n,mods,sec,m,true,controls);
            }
            if(!safe(q)||(!sim.arrived&&q.frames!==sec*60)){
              const why=q.invalid|| (q.collisions?'collision':q.contacts?'contact':q.red?'red':q.off?'off road':'interrupted');
              reasons[why]=(reasons[why]||0)+1;ok=false;break;
            }
            progress+=q.progress;
          }
          attempts++;
          if(ok){
            const loc=r.project(sim.ego.x,sim.ego.z,r.index(progress),-9,18);
            pool.push({s:progress,speed:sim.ego.speed,frame:sim.frame,snap:op.snap(),hash:fingerprint(),side:Math.abs(loc.side)>1.6?Math.sign(loc.side):0,
                       bias,score:progress+1.5*sim.ego.speed,arrived:sim.arrived,parent:origin,controls});
          }
          op.restore(origin.snap);
        }
      }
      if(!pool.length){done=true;return {done,why:'no safe continuation',reasons,cycles,seconds:winner.frame/60,station:winner.s};}
      const incumbent=lookahead?pool.reduce((a,b)=>a.score>b.score?a:b):null;
      if(lookahead==="secondMerge")rankSecondMerge(pool,sim,r,op,mods,safe,fingerprint,nearTurn);
      else if(lookahead)rankWithContinuation(pool,sim,r,op,mods,safe,fingerprint,nearTurn);
      if(previewSeconds&&!nearTurn){
        // Equivalent poses share a preview only when the complete traffic and
        // floating-point state fingerprint agrees.
        const seen=new Map();
        for(const node of pool){
          if(!seen.has(node.hash))seen.set(node.hash,preview(node));
          node.score+=seen.get(node.hash);
        }
      }
      pool.sort((a,b)=>Number(b.arrived)-Number(a.arrived)||b.score-a.score);
      beam=[];
      if(nearTurn){for(const b of [0,-.46,.46]){
        const q=pool.find(v=>v.bias===b&&v.score>=pool[0].score-8);
        if(q)beam.push(q);
      }}
      for(const width of [30,8,.8])for(const q of pool) {
        if(beam.length<5&&!beam.some(old=>old.hash===q.hash||old.side===q.side&&Math.abs(old.s-q.s)<width))beam.push(q);
      }
      if(lookahead){
        if(!beam.some(b=>b.hash===incumbent.hash)){if(beam.length===5)beam.pop();beam.push(incumbent);}
        const histories=new Map();
        for(const q of pool){const p=q.parent;if(!histories.has(p))histories.set(p,{parent:p.parent,controls:p.controls});
          q.parent=histories.get(p);}
      }
      winner=pool.toSorted((a,b)=>Number(b.arrived)-Number(a.arrived)||b.s-a.s)[0];cycles++;
      if(winner.s>bestStation+2){bestStation=winner.s;lastAdvance=winner.frame;}
      done=Boolean(winner.arrived)||winner.frame-lastAdvance>=90*60;
      return {done,atGoal:Boolean(winner.arrived),why:done&&!winner.arrived?'no route progress':null,reasons,cycles,seconds:winner.frame/60,station:winner.s,attempts,lookahead};
    }finally{op.restore(base);if(fingerprint()!==hash)throw Error('Training search altered its origin');}
  }
  function result(){
    const tapes=[];let w=winner;while(w.parent){tapes.push(w.controls);w=w.parent;}
    return {controls:tapes.reverse().flat(),arrival:Boolean(winner.arrived),endFrame:winner.frame,sourceFrame:start.frame};
  }
  function measureWinner(){
    try {op.restore(winner.snap);if(fingerprint()!==winner.hash)throw Error('Different selected history');
      return {frame:sim.frame,remainingM:sim.remaining()};
    }finally{op.restore(base);if(fingerprint()!==hash)throw Error('Changed search origin');}
  }
  return {advance,result,measureWinner};
}
