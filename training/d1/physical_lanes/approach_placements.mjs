// Source placements are physically driven with a request to stop upstream. Never used by the native driver.
import {existsSync,readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {gunzipSync,gzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {Network} from '../../../src/network.js';
import {WalkingNetwork} from '../../../src/walking.js';
import {Simulation} from '../../../src/simulation.js';
import {terrainElevation} from '../../../src/terrain-profile.js';
import {createRoadHeights} from '../../../src/city-roads.js';
import {startModelRoute} from '../../../scripts/nike-commute/route-start.js';
import {placement} from './approach_source.mjs';
import {referenceGeometry} from '../../../scripts/nike-commute/operator-reference.js';
import {compareReturn} from './return_lane.mjs';

const [out,...args]=process.argv.slice(2);const waitForGap=args.includes("--observed-gap"),witness=args.includes("--witness"),seeds=args.filter(v=>!v.startsWith("--"));const allowed=[361003,361019,361037,361051,363017,363029,367043,367021];
const data=n=>JSON.parse(gunzipSync(readFileSync(new URL('../../../public/data/'+n+'.json.gz',import.meta.url))));
const d=data('portland'),net=new Network(d),walk=new WalkingNetwork(d,data('crossings'),net),el=terrainElevation(d.terrain),roadElevation=createRoadHeights(d.roads,el);
mkdirSync(out,{recursive:true});
for(const seed of seeds.map(Number)){if(!allowed.includes(seed))throw Error('Unregistered training seed');
 for(const [site,start] of [['bridge',207],['ramp',10977]]){
  const p=out+'/'+seed+'-'+site;if(witness){if(!existsSync(p+'.json')||existsSync(p+'.witness.json')||!JSON.parse(readFileSync(p+'.json')).at)continue;}else if(existsSync(p+'.json'))continue;
  const sim=new Simulation(d,{elevation:el,roadElevation},net,walk,{ephemeral:true});sim.density='moderate';
  const trip=startModelRoute(sim,seed,start);sim.lockstep=true;sim.setMode('agent');
  const {end,bar,stop,at,source,tape}=placement(sim,trip,net,seed,waitForGap);
  let reason='no green stopped opening';
  let outcomes=null,sha=null;
  if(at){const bytes=gzipSync(JSON.stringify(tape));sha=createHash('sha256').update(bytes).digest('hex');
   if(witness){const old=JSON.parse(readFileSync(p+'.json'));if(old.sha!==sha||old.at.frame!==at.frame)throw Error('Changed independently collected physical placement');
    writeFileSync(p+'.witness.json',JSON.stringify({seed,site,frame:at.frame,source:sha,nearby:referenceGeometry(sim,{trafficOnly:true}).actors}));continue;}
   outcomes=compareReturn(sim,trip,net,at);writeFileSync(p+'.tape.gz',bytes);reason=outcomes.excluded??'physical trials';}
  else if(witness)throw Error('Lost the original placement');
  writeFileSync(p+'.json',JSON.stringify({seed,site,start,end,bar,stop,at,reason,source,sha,outcomes}));console.log(seed,site,reason,at?.frame,Object.values(outcomes?.results||{}).map(v=>[v.pace,v.ok,v.unsafeRear,v.end.red]),source.invalid??'');
 }
}
