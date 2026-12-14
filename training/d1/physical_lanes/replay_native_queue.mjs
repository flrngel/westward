// Verify actual native controls and save only detached referee poses, for independent queue evaluation.
import {createReadStream,readFileSync,createWriteStream,writeFileSync} from 'node:fs';
import {createInterface} from 'node:readline';
import {gunzipSync,createGzip} from 'node:zlib';
import {pipeline} from 'node:stream/promises';
import {once} from 'node:events';
import {Network} from '../../../src/network.js';
import {WalkingNetwork} from '../../../src/walking.js';
import {Simulation} from '../../../src/simulation.js';
import {terrainElevation} from '../../../src/terrain-profile.js';
import {createRoadHeights} from '../../../src/city-roads.js';
import {vehicleSample} from '../../../src/vehicle-sensors.js';
import {vehicleFootprint} from '../../../src/vehicle-contact.js';
import {startModelRoute} from '../../../scripts/nike-commute/route-start.js';
const [source,out]=process.argv.slice(2),rc=JSON.parse(readFileSync(source.replace(/\.jsonl$/,'.result.json'))),seed=rc.seed;
if(![367021,439031,481091].includes(seed)||rc.branchedFrom||rc.startFrame||rc.decisionInputSchema!=='road'||rc.trafficDensity!=='moderate')throw Error('Not a registered independent native source');
const data=n=>JSON.parse(gunzipSync(readFileSync(new URL('../../../public/data/'+n+'.json.gz',import.meta.url))));
const d=data('portland'),net=new Network(d),walk=new WalkingNetwork(d,data('crossings'),net),el=terrainElevation(d.terrain);
const sim=new Simulation(d,{elevation:el,roadElevation:createRoadHeights(d.roads,el)},net,walk,{ephemeral:true});sim.density='moderate';
startModelRoute(sim,seed,rc.routeStartM);sim.lockstep=true;sim.setMode('agent');const e=sim.ego,b={speed:0,lateral:0};let bus=[vehicleSample(e,b,0)],ticks=0;const sink=createGzip({level:2}),writing=pipeline(sink,createWriteStream(out+'/'+seed+'.jsonl.gz'));
for await(const l of createInterface({input:createReadStream(source),crlfDelay:Infinity})){
 const q=JSON.parse(l),op=q.operator;if(q.observationFrame!==sim.frame||op.trafficSeed!==seed||q.samples.length!==bus.length)throw Error('Different source');
 for(const [i,s]of bus.entries())for(const[k,v]of Object.entries(s))if(typeof v==='number'?Math.abs(q.samples[i][k]-v)>1e-5:q.samples[i][k]!==v)throw Error('Wrong physical vehicle instruments '+q.observationFrame);
 const a=sim.actors.filter(t=>Math.abs(t.y-e.y)<5&&Math.hypot(t.x-e.x,t.z-e.z)<65).map(t=>{const f=vehicleFootprint(t.kind);return [t.id,t.kind,t.x,t.z,t.yaw,f?.width??.55,f?.length??.55]});
 if(!sink.write(JSON.stringify({frame:sim.frame,observer:[e.x,e.z,e.yaw],actors:a})+'\n'))await once(sink,'drain');
 sim.command(q.command);bus=[];while(sim.frame<op.frame){sim.step(1/60);bus.push(vehicleSample(e,b,1/60))}
 if(Math.abs(e.odometer-op.odometerM)>1e-5||Math.abs(sim.remaining()-op.remainingM)>1e-5||e.collisions!==op.collisions||sim.safety.current.counts.contacts!==op.contacts.contacts)throw Error('Different applied native motion '+op.frame);
 ticks++;
}
if(ticks!==rc.controlTicks)throw Error('Truncated native drive');sink.end();await writing;writeFileSync(out+'/'+seed+'.json',JSON.stringify({seed,ticks,source,policyRevision:rc.policyRevision,routeStartM:rc.routeStartM,complete:true}));console.log(seed,ticks);
