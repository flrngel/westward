// Independent operator-side replay. The driver never imports this evaluator.
import fs from 'node:fs';
import readline from 'node:readline';
import {gunzipSync} from 'node:zlib';
import {Network} from '../../src/network.js';
import {Simulation} from '../../src/simulation.js';
import {WalkingNetwork} from '../../src/walking.js';
import {terrainElevation} from '../../src/terrain-profile.js';
import {createRoadHeights} from '../../src/city-roads.js';
import {startModelRoute} from './route-start.js';
import {referenceGeometry} from './operator-reference.js';

const [log,...requested]=process.argv.slice(2);
if(!log || !requested.length)throw Error('Pass the continuous Nike model JSONL and observation frame numbers');
const dense=requested.length===1&&requested[0]==='--traffic-targets';
const frames=new Set(dense?[]:requested.map(Number));
const dataFile=name=>JSON.parse(gunzipSync(fs.readFileSync(new URL('../../public/data/'+name+'.json.gz',import.meta.url))));
const data=dataFile('portland'),net=new Network(data);
const walking=new WalkingNetwork(data,dataFile('crossings'),net);
data.markedCrossings=walking.markings;data.walkableSegments=walking.pavement;
const elevation=terrainElevation(data.terrain),roadElevation=createRoadHeights(data.roads,elevation);
const sim=new Simulation(data,{elevation,roadElevation},net,walking,{ephemeral:true});

let pending;
for await(const line of readline.createInterface({input:fs.createReadStream(log)})){
  const row=JSON.parse(line);
  if(sim.frame===0){
    sim.density=row.operator.trafficDensity??'city';
    startModelRoute(sim,row.operator.trafficSeed??8421,row.operator.routeStartM??0);sim.lockstep=true;sim.setMode('agent');
  }
  if(row.observationFrame!==sim.frame)throw Error('Noncontinuous input at '+sim.frame);
  if(dense)pending=referenceGeometry(sim,{trafficOnly:true});
  else if(frames.has(sim.frame))pending=referenceGeometry(sim);
  const incidentStart=sim.safety.current.events.length;
  sim.command(row.command);
  while(sim.frame<row.operator.frame)sim.step(1/60);
  if(Math.abs(sim.ego.odometer-row.operator.odometerM)>.001 ||
    Math.abs(sim.ego.speed*2.23693629-row.operator.speedMph)>.001 || sim.ego.collisions!==row.operator.collisions)
    throw Error('Replay diverged at '+sim.frame);
  if(dense){
    pending.incidentsAfterControl=sim.safety.current.events.slice(incidentStart).map(e=>({
      frame:e.frame,type:e.type,vehicleId:e.vehicleId,personId:e.personId,outcome:e.outcome,dismounted:e.dismounted
    }));
  }
  if(dense&&row.operatorReference){
    const ref=row.operatorReference,actors=new Map(pending.actors.map(a=>[a.actorId,a]));
    const actorMatches=a=>{
      const b=actors.get(a.actorId);
      return b&&a.kind===b.kind&&Math.hypot(...a.center.map((n,i)=>n-b.center[i]))<.001&&Math.abs(a.axisDeg-b.axisDeg)<.01;
    };
    const signalMatches=(a,i)=>{
      const b=pending.signals[i];
      return a.aspect===b.aspect&&a.onRoute===b.onRoute&&Math.hypot(...a.center.map((n,j)=>n-b.center[j]))<.001;
    };
    if(ref.frame!==pending.frame||actors.size!==ref.actors.length||!ref.actors.every(actorMatches)||
      pending.signals.length!==ref.signals.length||!ref.signals.every(signalMatches))
      throw Error('Traffic replay disagrees with the recorded exposure at '+pending.frame);
  }
  if(pending){
    if(!process.stdout.write(JSON.stringify(pending)+'\n')){
      await new Promise(resolve=>process.stdout.once('drain',resolve));
    }
    frames.delete(pending.frame);pending=null;
    if(!dense&&!frames.size)break;
  }
}
if(frames.delete(sim.frame))console.log(JSON.stringify(referenceGeometry(sim)));
if(frames.size)throw Error('Missing frames '+[...frames].join(', '));
