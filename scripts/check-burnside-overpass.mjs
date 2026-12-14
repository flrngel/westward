// Regression for the I-405 tunnel wall visible at 00:17 in the Nike commute.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {Box3,Ray,Triangle,Vector3} from 'three';
import {Network} from '../src/network.js';
import {WalkingNetwork} from '../src/walking.js';
import {Simulation} from '../src/simulation.js';
import {terrainElevation} from '../src/terrain-profile.js';
import {addRoad,createRoadHeights} from '../src/city-roads.js';
import {GeometryBatch} from '../src/city-surfaces.js';
import {allowedLanes,laneOffset,pavementHeight,pointAt,roadTileCount} from '../src/road-profile.js';
import {vehicleProfiles} from '../src/vehicle-contact.js';

const load=name=>JSON.parse(gunzipSync(readFileSync(new URL('../public/data/'+name+'.json.gz',import.meta.url))));
const data=load('portland'),net=new Network(data),walking=new WalkingNetwork(data,load('crossings'),net);
const elevation=terrainElevation(data.terrain),roadHeight=createRoadHeights(data.roads,elevation);
const sim=new Simulation(data,{elevation,roadElevation:roadHeight},net,walking,{ephemeral:true});
sim.density='empty';
const upper=net.edges.filter(e=>[44706406,150841532,150841536].includes(e.road.wayId));
const ramp=net.edges.find(e=>e.road.wayId===23530420&&e.segment.index===2);
assert.equal(upper.length,6);
const batch=new GeometryBatch(),tiles=roadTileCount(ramp.length);
for(let j=0;j<tiles;j++)addRoad(batch,{road:ramp.road,i:ramp.segment.index,from:j/tiles,to:(j+1)/tiles},{roadHeight,elevation},true);
const triangles=[];
for(let i=0;i<batch.index.length;i+=3)triangles.push(new Triangle(...batch.index.slice(i,i+3).map(n=>new Vector3().fromArray(batch.pos,3*n))));

const {width,length}=vehicleProfiles.ego;
let crossingSamples=0,minFloorGap=Infinity,minShellGap=Infinity;
for(const e of upper)for(const lane of allowedLanes(e)){
  for(let along=0;along<=e.length;along+=.25){
    const t=along/e.length,[x,z]=pointAt(e,t,laneOffset(e,lane));
    const y=pavementHeight(e,x,z,roadHeight);
    assert.notEqual(y,null);
    const position=new Vector3(x,y,z);
    const car=new Box3(new Vector3(-width/2,.03,-length/2),new Vector3(width/2,1.48,length/2));
    const local=p=>p.clone().sub(position).applyAxisAngle(new Vector3(0,1,0),-e.yaw);
    for(const tri of triangles)
      assert.ok(!car.intersectsTriangle(new Triangle(local(tri.a),local(tri.b),local(tri.c))),'rendered ramp geometry entered the vehicle');
    const below=pavementHeight(ramp,x,z,roadHeight);
    if(below===null)continue;
    crossingSamples++;minFloorGap=Math.min(minFloorGap,y-below);
    const ray=new Ray(new Vector3(x,y+10,z),new Vector3(0,-1,0)),hit=new Vector3();
    for(const tri of triangles)if(ray.intersectTriangle(tri.a,tri.b,tri.c,false,hit))
      minShellGap=Math.min(minShellGap,y-hit.y);
  }
}
assert.ok(crossingSamples>10&&minFloorGap>5.5&&minShellGap>0,'separate the upper pavement from the lower tunnel roof');

function start(edge,t,yaw=edge.yaw,offset=laneOffset(edge,0)){
  const [x,z]=pointAt(edge,t,offset);
  sim.reset('burnside','nike',8421,{start:{edge,t,x,z,yaw}});
}
function drive(meters){
  for(let n=0;n<1800&&sim.ego.odometer<meters;n++){
    sim.actions={throttle:sim.ego.speed<8?.65:.1,steer:0,brake:0};
    sim.step(1/60);
    assert.equal(sim.ego.motion,'road');
    assert.equal(sim.ego.collisions,0,'clear travel along the lane');
  }
  assert.ok(sim.ego.odometer>=meters);
}
start(upper.find(e=>e.road.wayId===44706406&&e.ux<0),.4);drive(85);
assert.ok(sim.ego.x< -495,'crossed the former obstruction on the upper level');
start(ramp,.60);drive(34);
assert.ok(sim.ego.edge===ramp&&sim.ego.t>.9,'advanced inside the lower bore');

// Turn broadside to the actual wall below. Forward must stop and reverse must
// pull away from it without starting a new episode.
start(ramp,.78,ramp.yaw+Math.PI/2,0);
for(let n=0;n<300&&!sim.ego.collisions;n++){sim.actions={throttle:.4,steer:0,brake:0};sim.step(1/60);}
assert.equal(sim.ego.collisions,1);assert.equal(sim.ego.speed,0);
const stop={x:sim.ego.x,z:sim.ego.z};
sim.setGear('R');
for(let n=0;n<60;n++){sim.actions={throttle:.45,steer:0,brake:0};sim.step(1/60);}
assert.ok(Math.hypot(sim.ego.x-stop.x,sim.ego.z-stop.z)>.5,'reverse away from the tunnel wall');
console.log(JSON.stringify({crossingSamples,minFloorGapM:minFloorGap,minShellGapM:minShellGap,upperDriveM:85,lowerDriveM:34,tunnelWallImpacts:sim.ego.collisions}));
