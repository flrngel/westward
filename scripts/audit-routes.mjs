// Run offline against the bundled map. Optional outputs document every corridor
// way and export the routed lane paths for independent GIS inspection.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
import {parseArgs} from 'node:util';
import {gunzipSync} from 'node:zlib';
import {Network} from '../src/network.js';
import {WalkingNetwork} from '../src/walking.js';
import {locations,ll} from '../src/road-utils.js';
import {routeChoices} from '../src/navigation.js';
import {routeRoadLegs} from '../src/route-legs.js';
import {routeStations,routePoint} from '../src/route-geometry.js';
import {allowedLanes,laneFits,laneOffset,pointAt,pavementHeight} from '../src/road-profile.js';
import {createRoadHeights} from '../src/city-roads.js';
import {terrainElevation} from '../src/terrain-profile.js';

const {values}=parseArgs({options:{manifest:{type:'string'},geojson:{type:'string'}}});
const asset=name=>readFileSync(new URL('../public/data/'+name+'.json.gz',import.meta.url));
const mapFile=asset('portland'),walkingFile=asset('crossings');
const parse=bytes=>JSON.parse(gunzipSync(bytes));
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const data=parse(mapFile),net=new Network(data);
new WalkingNetwork(data,parse(walkingFile),net);
const terrain=terrainElevation(data.terrain),height=createRoadHeights(data.roads,terrain);
// Pavement coverage alone cannot detect a lane that runs through opposing traffic.
function innerLane(wayId){
  const samples=[];
  for(const edge of net.edges)if(edge.road.wayId===wayId){
    const n=Math.ceil(edge.length/.25);
    for(let i=0;i<=n;i++)samples.push(pointAt(edge,i/n,laneOffset(edge,0)));
  }
  assert.ok(samples.length,'Missing divided carriageway '+wayId);return samples;
}
for(const [a,b] of [[1186134761,1186134762],[58690325,58690361],[58690286,58690378]]){
  const opposing=innerLane(b);
  for(const [x,z] of innerLane(a))assert.ok(opposing.every(p=>(p[0]-x)**2+(p[1]-z)**2>2.6**2),
    'Opposing through lanes overlap on OSM ways '+a+' and '+b);
}
const deck=net.edges.find(e=>e.road.wayId===425464044);
// The eastbound Walker lane carries on across the freeway ramp junction.
// Joining the westbound one-way branch used to pinch this lane shut.
const walker=net.edges.find(e=>e.road.wayId===23552896 && !e.forward);
assert.ok(walker && [0,.1,.5,1].every(t=>laneFits(walker,t,0)),
  'Walker must keep its opposing through lane at the OR 217 ramps');
const overFirst=pavementHeight(deck,671.5,-350.3,height);
assert.ok(overFirst-terrain(671.5,-350.3)>3,'Burnside deck must clear the NW 1st Avenue sidewalk');
const startPoints=new Map(locations.map(place=>[place.id,net.spawn(place)]));
const gate=net.nodes.get(333990124),goal=startPoints.get('nike');
assert.equal(goal.edge.road.name,'Southwest Murray Boulevard');
assert.ok(goal.edge.dz>0&&Math.hypot(goal.x-gate.x,goal.z-gate.z)<30,'Southbound public frontage at Bowerman Drive');
const round=(n,d=3)=>Number(n.toFixed(d));
const wgs=(x,z)=>ll(x,z).map(n=>round(n,7));
const issues=[];
const geojson={type:'FeatureCollection',features:[]};

function checkRoute(route,start,end){
  assert.equal(route.edges[0],start.edge);assert.equal(route.edges.at(-1),end.edge);
  assert.equal(route.startT,start.t);assert.equal(route.endT,end.t);
  let total=0;
  for(const [i,edge] of route.edges.entries()){
    assert.ok(edge.drivable&&edge.road.oneway!==(edge.forward?-1:1),'Invalid travel direction or access');
    const lanes=allowedLanes(edge),part=route.geometry[i];
    for(let l=Math.min(part.from,part.to);l<=Math.max(part.from,part.to);l++){
      assert.ok(lanes.includes(l),'Route selected a restricted lane');
    }
    if(i){
      const prev=route.edges[i-1];
      assert.equal(prev.b,edge.a,'Disconnected road nodes');
      assert.ok(net.turnAllowed(prev,edge),'Restricted turn');
    }
    total+=edge.length*((i===route.edges.length-1?route.endT:1)-(i===0?route.startT:0));
  }
  assert.ok(Math.abs(total-route.meters)<1e-5,'Partial edge distances must be conserved');
  assert.ok(Math.abs(routeRoadLegs(route).reduce((sum,l)=>sum+l.meters,0)-total)<1e-5);
}

function inspectGeometry(route,number,corridor,trip){
  let count=0,unsupported=0,submerged=0,maxJoinGap=0;
  const failures=[],ways=[];
  for(const [i,edge] of route.edges.entries()){
    const lo=i===0?route.startT:0,hi=i===route.edges.length-1?route.endT:1;
    let run=ways.at(-1);
    if(!run||run.id!==edge.road.wayId||run.forward!==edge.forward){
      run={id:edge.road.wayId,forward:edge.forward,from:edge.a.id,to:edge.b.id};ways.push(run);
    }else run.to=edge.b.id;
    const stations=new Set(routeStations(route,i));
    const steps=Math.max(1,Math.ceil((hi-lo)*edge.length/3));
    for(let k=0;k<=steps;k++)stations.add(lo+(hi-lo)*k/steps);
    const adjacent=route.edges.slice(Math.max(0,i-1),i+2),coordinates=[];
    for(const t of [...stations].sort((a,b)=>a-b)){
      const p=routePoint(route,i,t);count++;
      const surfaces=adjacent.map(e=>[e,pavementHeight(e,...p,height)]).filter(([,y])=>y!==null);
      if(!surfaces.length){unsupported++;if(failures.length<4)failures.push({way:edge.road.wayId,t,point:wgs(...p),cause:'unsupported'});}
      else if(!surfaces.some(([e,y])=>e.road.bridge||e.road.tunnel||y>=terrain(...p)-.03)){
        submerged++;if(failures.length<4)failures.push({way:edge.road.wayId,t,point:wgs(...p),cause:'terrain above road'});
      }
      if(values.geojson&&corridor)coordinates.push(wgs(...p));
    }
    if(i){
      const previous=routePoint(route,i-1,1),next=routePoint(route,i,0);
      maxJoinGap=Math.max(maxJoinGap,Math.hypot(previous[0]-next[0],previous[1]-next[1]));
    }
    if(values.geojson&&corridor)geojson.features.push({type:'Feature',properties:{route:number,sequence:i+1,way:run.id,name:edge.road.name,ref:edge.road.ref||'',kind:edge.road.kind},geometry:{type:'LineString',coordinates}});
  }
  const summary={samples:count,unsupported,terrainAboveRoad:submerged,maxJoinGapM:round(maxJoinGap,6)};
  if(unsupported||submerged||maxJoinGap>.01)issues.push({trip,number,summary,failures});
  if(!corridor)return summary;
  return {number,via:route.via,meters:round(route.meters),modeledSeconds:round(route.seconds),edges:route.edges.length,geometry:summary,
    legs:routeRoadLegs(route).map(l=>({...l,meters:round(l.meters)})),ways};
}

let pairCount=0,pathCount=0,pointCount=0,maxEndpointGap=0;const alternatives=[];
for(const [a,start] of startPoints)for(const [b,end] of startPoints){
  if(a===b)continue;
  const choices=routeChoices(net,start,end);
  assert.ok(choices.length,`No route from ${a} to ${b}`);pairCount++;
  for(const [i,r] of choices.entries()){
    checkRoute(r,start,end);pathCount++;
    const corridor=a==='burnside'&&b==='nike';
    const inspected=inspectGeometry(r,i+1,corridor,a+' to '+b);
    if(corridor)alternatives.push(inspected);
    pointCount+=(corridor?inspected.geometry:inspected).samples;
    const first=routePoint(r,0,r.startT),last=routePoint(r,r.edges.length-1,r.endT);
    const gap=Math.max(Math.hypot(first[0]-start.x,first[1]-start.z),Math.hypot(last[0]-end.x,last[1]-end.z));
    maxEndpointGap=Math.max(maxEndpointGap,gap);
    if(gap>.01)issues.push({trip:a+' to '+b,number:i+1,endpointGap:gap});

  }
}
if(issues.length)throw Error(JSON.stringify(issues));
const point=s=>({lonLat:wgs(s.x,s.z),osmWay:s.edge.road.wayId,fromNode:s.edge.a.id,toNode:s.edge.b.id,fraction:round(s.t,8)});
const report={schemaVersion:1,mapTimestamp:data.timestamp,mapSha256:sha(mapFile),crossingsSha256:sha(walkingFile),
  origin:point(startPoints.get('burnside')),destination:point(goal),campusEntrance:{node:gate.id,lonLat:wgs(gate.x,gate.z),distanceFromGoalM:round(Math.hypot(gate.x-goal.x,gate.z-goal.z))},
  presets:{places:locations.length,directedPairs:pairCount,verifiedPaths:pathCount,laneSamples:pointCount,maxEndpointGapM:round(maxEndpointGap,6)},alternatives};
if(values.manifest)writeFileSync(values.manifest,JSON.stringify(report)+'\n');
if(values.geojson)writeFileSync(values.geojson,JSON.stringify(geojson)+'\n');
console.log(JSON.stringify({presets:report.presets,corridor:alternatives.map(({via,meters,edges,geometry})=>({via,meters,edges,...geometry}))},null,2));
