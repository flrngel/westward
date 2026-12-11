import {createReadStream,readFileSync,writeFileSync} from 'node:fs';
import {createInterface} from 'node:readline';
import {gunzipSync} from 'node:zlib';
import {Network} from '../../src/network.js';
import {WalkingNetwork} from '../../src/walking.js';
import {Simulation} from '../../src/simulation.js';
import {terrainElevation} from '../../src/terrain-profile.js';
import {createRoadHeights} from '../../src/city-roads.js';
import {startModelRoute} from '../../scripts/nike-commute/route-start.js';
import {vehicleSample} from '../../src/vehicle-sensors.js';
import {compareReturn} from './physical_lanes/return_lane.mjs';
const [source,output,aspect='green',shadow,paceStudy]=process.argv.slice(2),seed=152009;
const verified=shadow&&JSON.parse(readFileSync(shadow,'utf8'));
const eligible=verified?.events.filter(e=>e.frame<verified.firstMismatch&&e.aspect===aspect&&e.original.length===1&&e.original[0]==='yield'&&e.proposed.some(p=>p.allowed));
const frames=eligible?.length?new Set([eligible[0].frame,eligible[Math.floor(eligible.length/2)].frame,eligible.at(-1).frame]):null;
if(shadow&&!frames)throw Error('No verified opportunities');
if(!['green','red'].includes(aspect))throw Error('Expected a visible red or green observation');
const data=s=>JSON.parse(gunzipSync(readFileSync(new URL('../../public/data/'+s+'.json.gz',import.meta.url))));
const d=data('portland'),net=new Network(d),walk=new WalkingNetwork(d,data('crossings'),net),el=terrainElevation(d.terrain);
const sim=new Simulation(d,{elevation:el,roadElevation:createRoadHeights(d.roads,el)},net,walk,{ephemeral:true});sim.density='moderate';
const trip=startModelRoute(sim,seed,0);sim.lockstep=true;sim.setMode('agent');
let prev=-1e5,rows=0;const trials=[],before={lateral:0,speed:0};let samples=[vehicleSample(sim.ego,before,0)];
for await(const l of createInterface({input:createReadStream(source),crlfDelay:Infinity})){
  const q=JSON.parse(l),op=q.operator,f=q.observationFrame,g=q.modelInput.road;
  if(q.observationFrame!==sim.frame||op.trafficDensity!=='moderate'||op.trafficSeed!==seed||q.samples.length!==samples.length)throw Error('Different physical placement');
  for(const [i,v] of samples.entries())for(const [k,a] of Object.entries(v)){const b=q.samples[i][k];if(typeof a==='number'?Math.abs(a-b)>1e-5:a!==b)throw Error('Wheel or IMU mismatch at '+f+' '+k);}
  if((frames?frames.has(f):f>=4200 && f>=prev+240) && (frames || q.operatorReference) && !q.modelInput.vehicle.wheelSpeedMps && g.signalForOurApproach===aspect && g.signalEvidence==='visible housing' && g.merging && !q.roadScene.crosswalk && !q.roadScene.occludedSides.length && q.roadScene.laneOffsetFromItineraryM>2.5){
    const val=compareReturn(sim,trip,net,{seed,frame:f,station:q.observation.routeEstimate.stationM,side:1,...(["pace","terminal"].includes(paceStudy)?{upstreamBar:g.stopLineAheadM,terminalController:paceStudy==="terminal"}:{})});trials.push(val);prev=f;
    if(trials.length===(frames?.size??4))break;
  }
  sim.command(q.command);samples=[];while(sim.frame<op.frame){sim.step(1/60);samples.push(vehicleSample(sim.ego,before,1/60));}
  if(Math.abs(sim.ego.odometer-op.odometerM)>1e-5||sim.ego.collisions!==op.collisions)throw Error('Different applied motion');rows++;
}
if(frames&&trials.length!==frames.size)throw Error('Missing verified opportunity');
writeFileSync(output,JSON.stringify({seed,aspect,verifiedTicks:rows,trials},null,2));console.log(trials.map(t=>t.results?[t.frame,Object.values(t.results).map(a=>[a.pace,a.ok,a.settledAtS,a.minStopRoom,a.unsafeRear])]:[t.frame,t.excluded,t.arms?.stay?.ok,t.arms?.shift?.ok,t.arms?.stay?.endM,t.arms?.shift?.endM]));
