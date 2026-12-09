// Audit the archival physical scene before adding any detached training-only labels.
import {writeFileSync,readFileSync,createReadStream,createWriteStream,renameSync,mkdirSync,existsSync} from 'node:fs';import {createInterface} from 'node:readline';import {resolve} from 'node:path';import {gunzipSync} from 'node:zlib';import {once} from 'node:events';
const [source, corpus, output, seedArg] = process.argv.slice(2);
if(!seedArg)throw Error('Usage: node export_paths.mjs ARCHIVED_SOURCE CORPUS OUTPUT SEED');
const root=resolve(source);const mod=f=>import(root+'/'+f+'.js');
const {Network}=await mod('src/network'),{WalkingNetwork}=await mod('src/walking'),{Simulation}=await mod('src/simulation'),{terrainElevation}=await mod('src/terrain-profile'),{createRoadHeights}=await mod('src/city-roads'),{startModelRoute}=await mod('scripts/nike-commute/route-start'),{vehicleProfiles}=await mod('src/vehicle-contact'),{vehicleSample}=await mod('src/vehicle-sensors');
const data=f=>JSON.parse(gunzipSync(readFileSync(root+'/public/data/'+f+'.json.gz')));
const d=data('portland'),net=new Network(d),walk=new WalkingNetwork(d,data('crossings'),net),el=terrainElevation(d.terrain),rh=createRoadHeights(d.roads,el);
const seed=Number(seedArg);if(![8421,17389,29443].includes(seed))throw Error('Independent data only');
const ep=resolve(corpus),out=resolve(output);mkdirSync(out,{recursive:true});const manifest=JSON.parse(readFileSync(ep+'/'+seed+'/sections.json','utf8'));const sim=new Simulation(d,{elevation:el,roadElevation:rh},net,walk,{ephemeral:true});
const {road}=await import('./reference_follower.mjs');const {onboardItinerary}=await mod('src/onboard-itinerary');
for(const [i,seg] of manifest.segments.entries()){
 const rec=JSON.parse(readFileSync(ep+'/'+seg.directory+'/drive.result.json'));sim.density=rec.trafficDensity;
 const {route,start}=startModelRoute(sim,seed,rec.routeStartM||0);const p=road(onboardItinerary(route,start,net),start).p;
 writeFileSync(out+'/'+seed+'-'+i+'.json',JSON.stringify(p));
}
