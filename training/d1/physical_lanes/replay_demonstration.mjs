// Reconstruct labels on the same simulator revision as the camera collector.
// The controls and all future measurements stay in the offline dataset builder.
import {createWriteStream,readFileSync,renameSync,rmSync} from 'node:fs';
import {once} from 'node:events';
import {gunzipSync} from 'node:zlib';
import {Network} from '../../../src/network.js';
import {WalkingNetwork} from '../../../src/walking.js';
import {Simulation} from '../../../src/simulation.js';
import {terrainElevation} from '../../../src/terrain-profile.js';
import {createRoadHeights} from '../../../src/city-roads.js';
import {vehicleSample} from '../../../src/vehicle-sensors.js';
import {startModelRoute} from '../../../scripts/nike-commute/route-start.js';
import {referenceGeometry,routeSignalCrossings} from '../../../scripts/nike-commute/operator-reference.js';

const [seedArg,tape,receipt,target,durationArg='600']=process.argv.slice(2);
const seed=Number(seedArg),seconds=Number(durationArg);
if(!Number.isSafeInteger(seed)||seed===61583||!target||!Number.isSafeInteger(seconds)||seconds<1)
  throw Error('Expected a training seed, control tape, verified receipt, output and positive duration');
const source=JSON.parse(readFileSync(receipt));
if(!source.verified||source.seed!==seed||source.verified.red||source.verified.off||source.verified.collisions||source.verified.contacts||source.verified.disabled)
  throw Error('A verified incident-free training demonstration is required');
const data=n=>JSON.parse(gunzipSync(readFileSync(new URL('../../../public/data/'+n+'.json.gz',import.meta.url))));
const d=data('portland'),net=new Network(d),walk=new WalkingNetwork(d,data('crossings'),net);
const elevation=terrainElevation(d.terrain),roadElevation=createRoadHeights(d.roads,elevation);
const sim=new Simulation(d,{elevation,roadElevation},net,walk,{ephemeral:true});sim.density='moderate';
startModelRoute(sim,seed,0);sim.lockstep=true;sim.setMode('agent');
const cross=routeSignalCrossings(sim);const ring=[],last={speed:0,lateral:0};let bus=[vehicleSample(sim.ego,last,0)];
const limit=5*seconds+15,tmp=target+'.partial',sink=createWriteStream(tmp);
let count=0;
try{
  for(const line of readFileSync(tape,'utf8').trim().split('\n')){
    if(count===limit)break;
    const [frame,command]=JSON.parse(line),e=sim.ego;
    if(frame!==sim.frame||sim.arrived||sim.disabled)throw Error('Different demonstration prefix');
    ring.push({frame,command,bus,x:e.x,z:e.z,yaw:e.yaw,speed:e.speed,odo:e.odometer,remaining:sim.remaining(),source:frame%300===0?referenceGeometry(sim,{trafficOnly:true}).actors:null});
    if(ring.length===16){
      const a=ring[0],at=j=>{const b=ring[j],dx=b.x-a.x,dz=b.z-a.z;return [-dx*Math.cos(a.yaw)+dz*Math.sin(a.yaw),dx*Math.sin(a.yaw)+dz*Math.cos(a.yaw),b.speed]};
      const row={frame:a.frame,command:a.command,bus:a.bus,source:a.source,remaining:a.remaining,odo:a.odo,evaluator:{future1:at(5),future3:at(15)}};
      if(!sink.write(JSON.stringify(row)+'\n'))await once(sink,'drain');ring.shift();
    }
    bus=[];sim.command(command);
    for(let i=0;i<12;i++){
      sim.step(1/60);const events=[];cross(events);
      if(sim.disabled||e.motion!=='road'||e.collisions||sim.safety.current.counts.contacts||events.some(x=>x.aspect==='red'))throw Error('Unsafe demonstration replay at '+sim.frame);
      bus.push(vehicleSample(e,last,1/60));
    }
    count++;
  }
  if(count!==limit)throw Error('Incomplete demonstration prefix');
  sink.end();await once(sink,'finish');renameSync(tmp,target);
}catch(e){sink.destroy();rmSync(tmp,{force:true});throw e}
