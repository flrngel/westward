// Reproduce a banked, uphill lane on the Nike commute in the actual simulator.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {Group,PerspectiveCamera,Vector3} from 'three';
import {Network} from '../src/network.js';
import {WalkingNetwork} from '../src/walking.js';
import {terrainElevation} from '../src/terrain-profile.js';
import {createRoadHeights} from '../src/city-roads.js';
import {pavementHeight,laneOffset,pointAt} from '../src/road-profile.js';
import {Simulation} from '../src/simulation.js';
import {vehicleProfiles} from '../src/vehicle-contact.js';
import {Graphics} from '../src/graphics.js';
import {CAMERAS} from '../src/rig.js';

const load=name=>JSON.parse(gunzipSync(readFileSync(new URL('../public/data/'+name+'.json.gz',import.meta.url))));
const data=load('portland'),net=new Network(data);
const walking=new WalkingNetwork(data,load('crossings'),net);
const elevation=terrainElevation(data.terrain),roadElevation=createRoadHeights(data.roads,elevation);
const s=new Simulation(data,{elevation,roadElevation},net,walking,{ephemeral:true});
s.density='empty';
const edge=net.edges.find(e=>e.a.id===40677197&&e.b.id===40677199);
const start={edge,t:.674535297221352,x:-3306.3569999025303,z:89.70091287647722,yaw:edge.yaw};
s.reset('burnside','nike',8421,{start});
function checkTyres(car,kind){
  const chassis=new Group();
  chassis.position.set(car.x,car.y,car.z);chassis.rotation.set(car.pitch,car.yaw,car.roll,'YXZ');
  const {axles,width}=vehicleProfiles[kind];
  let maxGap=0;
  for(const axle of axles)for(const side of [-1,1]){
    const p=chassis.localToWorld(new Vector3(side*(width/2-.055),0,axle));
    const y=pavementHeight(edge,p.x,p.z,roadElevation);
    assert.notEqual(y,null,'wheel must have pavement underneath it');
    maxGap=Math.max(maxGap,Math.abs(p.y-y));
  }
  assert.ok(maxGap<.012,kind+' tyre clearance '+maxGap+' m');
  return {chassis,maxGap};
}
const ego=s.ego;
assert.ok(-ego.pitch>.08&&ego.roll>.08,'spawned uphill with the driver-left wheels higher');
checkTyres(ego,'ego');
s.setGear('P');s.step(1/60);
const {chassis,maxGap}=checkTyres(ego,'ego');
const up=new Vector3(0,1,0).applyQuaternion(chassis.quaternion);
for(const spec of CAMERAS){
  const camera=new PerspectiveCamera();
  Graphics.prototype.alignSensor.call({egoMesh:chassis},camera,spec,16/9);
  const yaw=spec.yaw*Math.PI/180,tilt=spec.pitch*Math.PI/180;
  const expected=new Vector3(-Math.sin(yaw)*Math.cos(tilt),Math.sin(tilt),Math.cos(yaw)*Math.cos(tilt)).applyQuaternion(chassis.quaternion);
  assert.ok(camera.up.distanceTo(up)<1e-10);
  assert.ok(camera.position.distanceTo(chassis.localToWorld(new Vector3(...spec.position)))<1e-10);
  assert.ok(camera.getWorldDirection(new Vector3()).distanceTo(expected)<1e-10);
}
const car={...start,kind:'car',id:'test-commuter',y:ego.y,lane:0,offset:laneOffset(edge,0),
  decisionAt:Infinity,cruise:3,speed:3,plan:[],stopDistance:Infinity};
s.advanceActor(car,1/60);
const npc=checkTyres(car,'car');
console.log(JSON.stringify({street:edge.road.name,noseUpDeg:-ego.pitch*180/Math.PI,
  leftUpDeg:ego.roll*180/Math.PI,maxTyreGapMm:maxGap*1000,npcMaxTyreGapMm:npc.maxGap*1000,alignedCameras:CAMERAS.length}));

// Through the Burnside tunnel the DEM above the bore carries Barnes Road.
// Sweep the actual surfaces through the west portal and its open approach.
const westbound=net.edges.filter(e=>e.forward&&[32654068,27479657].includes(e.road.wayId));
let worst=0;
for(const edge of westbound){
  if(edge.road.wayId===27479657&&edge.segment.index>1)continue;
  for(let station=.25;station<edge.length;station+=.5){
    const t=station/edge.length,[x,z]=pointAt(edge,t,laneOffset(edge,0));
    const car={x,z,y:roadElevation(edge.road,x,z),edge,yaw:edge.yaw};
    s.surfaces.fitVehicle(car,'ego');
    worst=Math.max(worst,Math.abs(car.pitch));
  }
}
assert.ok(worst>.04&&worst<.16,'continuous uphill grade at both tunnel mouths');
console.log('Maximum tunnel and approach pitch:',(worst*180/Math.PI).toFixed(2),'degrees');

// The Sylvan ramp goes beneath two other ramps. Check both axles across the
// lower portal joints, then confirm that the upper carriageways keep their DEM.
const sylvan=net.edges.find(e=>e.road.wayId===30326231);
let pitch=0,roll=0;
for(const edge of [...sylvan.a.in,sylvan,...sylvan.b.out]){
  for(let station=.125;station<edge.length;station+=.25){
    const [x,z]=pointAt(edge,station/edge.length,laneOffset(edge,0));
    const car={x,z,edge,yaw:edge.yaw,y:pavementHeight(edge,x,z,roadElevation)};
    s.surfaces.fitVehicle(car,'ego');
    pitch=Math.max(pitch,Math.abs(car.pitch));roll=Math.max(roll,Math.abs(car.roll));
  }
}
assert.ok(pitch<.13&&roll<.10,'Sylvan portal grade must meet open pavement at both axles');
for(const edge of net.edges.filter(e=>[23425489,96451193].includes(e.road.wayId))){
  for(let d=0;d<edge.length;d+=1){
    const [x,z]=pointAt(edge,d/edge.length,laneOffset(edge,0));
    if(Math.hypot(x-sylvan.a.x,z-sylvan.a.z)<80)
      assert.ok(Math.abs(pavementHeight(edge,x,z,roadElevation)-elevation(x,z)-.2)<1e-6);
  }
}
console.log('Maximum Sylvan pitch / bank:',(pitch*180/Math.PI).toFixed(2),(roll*180/Math.PI).toFixed(2),'degrees');

// At the recorded Park Way collision both tyres and the visible road deck
// must sit above OR 217, with no vertical step at either abutment.
const park=net.edges.find(e=>e.forward&&e.road.wayId===32249348);
const freeway=net.edges.find(e=>e.road.wayId===1008864829&&e.segment.index===0);
const crossing=[-7769,1439];
const upper=pavementHeight(park,...crossing,roadElevation);
const lower=pavementHeight(freeway,...crossing,roadElevation);
assert.ok(Number.isFinite(upper)&&Number.isFinite(lower)&&upper-lower>4.5);
for(const [node,way] of [[park.a,103566501],[park.b,32249349]]){
  const approach=data.roads.find(r=>r.wayId===way);
  assert.ok(Math.abs(roadElevation(approach,node.x,node.z)-roadElevation(park.road,node.x,node.z))<.001);
}
console.log('Southwest Park Way deck separation:',(upper-lower).toFixed(2),'metres');
