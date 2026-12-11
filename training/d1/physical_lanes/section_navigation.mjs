// Export the same static, pre-trip navigation available to a driver in each training section.
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {Network} from '../../../src/network.js';
import {WalkingNetwork} from '../../../src/walking.js';
import {Simulation} from '../../../src/simulation.js';
import {terrainElevation} from '../../../src/terrain-profile.js';
import {createRoadHeights} from '../../../src/city-roads.js';
import {startModelRoute} from '../../../scripts/nike-commute/route-start.js';
import {onboardItinerary} from '../../../src/onboard-itinerary.js';
const d=n=>JSON.parse(gunzipSync(readFileSync(new URL('../../../public/data/'+n+'.json.gz',import.meta.url))));
const [settings,out]=process.argv.slice(2), cfg=JSON.parse(readFileSync(settings));
const city=d('portland'),net=new Network(city),el=terrainElevation(city.terrain);
const sim=new Simulation(city,{elevation:el,roadElevation:createRoadHeights(city.roads,el)},net,new WalkingNetwork(city,d('crossings'),net),{ephemeral:true});
mkdirSync(out,{recursive:true});
for(const station of cfg.stations){
  const {route,start}=startModelRoute(sim,cfg.train[0],station);
  writeFileSync(out+'/'+station+'.json',JSON.stringify(onboardItinerary(route,start,net)));
}
