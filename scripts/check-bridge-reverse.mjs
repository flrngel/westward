// Replay the photographed westbound position on Burnside's north railing.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {Network} from '../src/network.js';
import {Simulation} from '../src/simulation.js';
import {WalkingNetwork} from '../src/walking.js';
import {terrainElevation} from '../src/terrain-profile.js';
import {createRoadHeights} from '../src/city-roads.js';
import {local,project} from '../src/road-utils.js';
import {routePoint} from '../src/route-geometry.js';
import {pointAt,BRIDGE_RAIL_OFFSET} from '../src/road-profile.js';

const load=name=>JSON.parse(gunzipSync(readFileSync(new URL('../public/data/'+name+'.json.gz',import.meta.url))));
const data=load('portland'),net=new Network(data),walking=new WalkingNetwork(data,load('crossings'),net);
const elevation=terrainElevation(data.terrain),roadElevation=createRoadHeights(data.roads,elevation);
const sim=new Simulation(data,{elevation,roadElevation},net,walking,{ephemeral:true});
sim.density='empty';
sim.reset('burnside','beaverton');
const [x,z]=local(-122.6694,45.5232);
const {e:edge,t}=net.nearest(x,z,e=>e.ux<0&&e.road.name==='Burnside Bridge');
const rail=pointAt(edge,t,edge.segment.base.half+BRIDGE_RAIL_OFFSET);
const ego=sim.ego;
const direction={x:-edge.uz,z:edge.ux};
const inside=(x,z)=>(rail[0]-x)*direction.x+(rail[1]-z)*direction.z;
const episode=sim.safety.current.episodeId;
// HUD coordinates are rounded. Recreate the visible centre on the rail and
// slight heading angle, with the rear bumper pointed toward the river.
Object.assign(ego,{x:rail[0],z:rail[1],yaw:edge.yaw+.085,edge,t,wheelDeg:144,
  y:roadElevation(edge.road,...rail),speed:0});
sim.setGear('R');
let airborne=false;
for(let tick=0;tick<108;tick++){
  sim.actions={throttle:1,brake:0,steerKeys:0};
  sim.step(1/60);airborne||=ego.motion!=='road';
}
const reverseM=-((ego.x-rail[0])*edge.ux+(ego.z-rail[1])*edge.uz);
console.log(JSON.stringify({reverseM,deckClearanceM:inside(ego.x,ego.z),motion:ego.motion,airborne,speed:ego.speed}));
assert.ok(reverseM>2&&ego.speed<0,'reverse travels along the railing');
assert.equal(airborne,false,'all reverse ticks remain on the bridge');
assert.ok(inside(ego.x,ego.z)>.85,'car returns to the road side of the rail');
assert.equal(sim.safety.current.episodeId,episode);
sim.setGear('D');
for(let i=0;i<150;i++){sim.actions={throttle:.65,brake:0,steer:-.28};sim.step(1/60);}
assert.equal(ego.gear,'D');assert.equal(ego.motion,'road');
assert.ok(inside(ego.x,ego.z)>2,'steer back toward the driving lanes');
console.log(JSON.stringify({forwardSpeed:ego.speed,insideM:inside(ego.x,ego.z),sameEpisode:sim.safety.current.episodeId===episode}));
ego.speed=0;
const travelled=ego.odometer,contacts={...sim.safety.current.counts};
assert.equal(sim.recoverVehicle(),true);
assert.equal(ego.odometer,travelled);assert.deepEqual(sim.safety.current.counts,contacts);
assert.equal(sim.safety.current.events.at(-1).type,'operator_recovery');
assert.equal(sim.safety.current.episodeId,episode);
sim.lockstep=true;assert.equal(sim.recoverVehicle(),false);
// Genuine exits remain possible through a railing that gave way.
sim.lockstep=false;sim.reset('burnside','beaverton');
Object.assign(sim.ego,{x:rail[0]-direction.x*4,z:rail[1]-direction.z*4,edge,t,
  y:roadElevation(edge.road,...rail),yaw:Math.atan2(direction.x,direction.z),speed:8});
for(let i=0;i<90&&sim.ego.motion==='road';i++)sim.step(1/60);
assert.equal(sim.railGaps.length,1);assert.equal(sim.ego.motion,'airborne');

// A generically placed bridge barrier once crossed the Nike-bound ramp at
// the I-405 merge. Exercise the full car footprint on the planned approach.
sim.reset('burnside','nike');
const choice=sim.choices[0];
let samples=0;
for(const [i,edge] of choice.edges.entries()){
  for(let station=0;station<edge.length;station+=1){
    const t=station/edge.length,[x,z]=routePoint(choice,i,t);
    if(Math.hypot(x+451,z+207)>35)continue;
    const [ax,az]=routePoint(choice,i,Math.max(0,t-.2/edge.length));
    const [bx,bz]=routePoint(choice,i,Math.min(1,t+.2/edge.length));
    const pose={x,z,y:roadElevation(edge.road,x,z,edge.segment.index),yaw:Math.atan2(bx-ax,bz-az)};
    assert.equal(sim.surfaces.railContact(pose,pose,[],1/60),null,'I-405 merge must clear both bumpers');
    samples++;
  }
}
assert.ok(samples>50,'sampled the mapped ramp and freeway merge');
