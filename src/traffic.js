import {clamp, laneOffset, pointAt, roadWidth, speedLimit, MPH} from './road-utils.js';
import {allowedLanes,bikeOffset,laneCount,laneFits,pavementHeight} from './road-profile.js';
import {clearanceEnds,signalState} from './traffic-signals.js';
import {entryLanes,laneDecision,moveInLane,nearestLane,stoppedQueueGap} from './traffic-lanes.js';
import {blocksLanePassage,entersEgoClearance,vehicleFootprint} from './vehicle-contact.js';
import {trafficPresets as presets} from './traffic-presets.js';

const wrap=a=>Math.atan2(Math.sin(a),Math.cos(a));
const move=(a,b,d)=>a+clamp(b-a,-d,d);
export const halfLength={bus:5.8,van:2.5,car:2.2,bike:.95,pedestrian:.32};
const colors=[0xdfdfd6,0x395868,0xa84838,0xabbaaf,0x7f786e,0x345950,0xc4a974,0x454b50];
const fast=e=>/motorway|trunk/.test(e.road.kind);
const major=e=>/motorway|trunk|primary|secondary|tertiary/.test(e.road.kind);
const isMotor=a=>a.kind!=='bike'&&a.kind!=='pedestrian';
function chooseWeighted(items,random){
  if(!items.length)return null;
  const n=random()*items.at(-1).sum;
  let lo=0,hi=items.length-1;
  while(lo<hi){const mid=(lo+hi)>>1;if(items[mid].sum<n)lo=mid+1;else hi=mid;}
  return items[lo];
}
function addWeight(items,entry,weight){
  if(weight>0)items.push({...entry,sum:(items.at(-1)?.sum||0)+weight});
}
function clipCircle(e,x,z,r){
  const c=(x-e.a.x)*e.ux+(z-e.a.z)*e.uz;
  const off=(x-e.a.x)*e.uz-(z-e.a.z)*e.ux;
  if(Math.abs(off)>=r)return null;
  const half=Math.sqrt(r*r-off*off);
  return [c-half,c+half];
}
// Follow legal through movements on the driver's carriageway. A parallel road,
// an opposing carriageway and an overpass can all have the same street name.
function throughRoad(sim){
  const edges=new Map(),initial=[],inlets=[];
  let e=sim.ego.edge,station=-sim.ego.t*e.length;
  while(e && station<270 && !edges.has(e)){
    edges.set(e,station);
    for(const [from,to,list] of [[22,145,initial],[184,228,inlets]]){
      const lo=Math.max(0,from-station),hi=Math.min(e.length,to-station);
      addWeight(list,{e,lo,hi},(hi-lo)*laneCount(e));
    }
    station+=e.length;
    let next=null,best=-Infinity;
    for(const candidate of e.b.out){
      const alignment=e.ux*candidate.ux+e.uz*candidate.uz;
      if(!candidate.drivable||candidate.b===e.a||alignment<.35||!sim.net.turnAllowed(e,candidate))continue;
      const named=e.road.name && candidate.road.name===e.road.name;
      const score=alignment+(named ? .35 : 0)+(candidate.road.kind===e.road.kind ? .15 : 0);
      if(score>best){next=candidate;best=score;}
    }
    e=next;
  }
  return {edges,initial,inlets};
}
// Traffic enters the local scene from inbound lanes on its perimeter. Road length
// and lane count determine demand, so short OSM geometry pieces get no extra cars.
class Sources{
  constructor(sim){
    const {x,z,edge}=sim.ego;this.x=x;this.z=z;this.local=[];this.region=[];this.inlets=[];
    for(const e of sim.net.nearby(x,z,3)){
      if(e.road.kind==='service'||e.length<.5)continue;
      const same=(e.road.name&&e.road.name===edge.road.name);
      const weight=laneCount(e)*(major(e)?1.8:.65)*(same?3:1);
      for(const [r,list] of [[62,this.local],[214,this.region]]){
        const span=clipCircle(e,x,z,r);if(!span)continue;
        const lo=Math.max(0,span[0]),hi=Math.min(e.length,span[1]);
        if(hi>lo)addWeight(list,{e,lo,hi},(hi-lo)*weight);
      }
      // Sample inbound lane length in a band. A single circle can intersect
      // only a junction or a stop bar and starve that approach indefinitely.
      const outer=clipCircle(e,x,z,183),inner=clipCircle(e,x,z,133);
      if(outer){
        const lo=Math.max(0,outer[0]),hi=Math.min(e.length,inner?inner[0]:(outer[0]+outer[1])/2);
        if(hi>lo)addWeight(this.inlets,{e,lo,hi,same},(hi-lo)*weight);
      }
    }
    this.walks=sim.walking.nearby(x,z).filter(l=>Math.hypot((l.a.p[0]+l.b.p[0])/2-x,(l.a.p[1]+l.b.p[1])/2-z)<210);
  }
}
function clearSpawn(sim,a){
  const motor=isMotor(a),ux=Math.sin(a.yaw),uz=Math.cos(a.yaw);
  for(const other of [sim.ego,...sim.actors]){
    if(Math.abs(other.y-a.y)>2.7)continue;
    const dx=other.x-a.x,dz=other.z-a.z;
    if(a.kind==='pedestrian'){
      if(Math.hypot(dx,dz)<(other.kind==='pedestrian'?1.1:3))return false;
      continue;
    }
    const side=dx*uz-dz*ux,along=dx*ux+dz*uz;
    if(Math.abs(side)>(motor&&isMotor(other)?2.2:1.5))continue;
    const body=halfLength[a.kind]+(halfLength[other.kind]||2.2);
    if(Math.abs(along)<body+2.1+(motor?Math.min(a.desired,other.speed||0)*.65:1))return false;
  }
  return true;
}
function newWalker(sim,sources,initial){
  if(!sources.walks.length)return null;
  let walk=sources.walks[Math.floor(sim.random()*sources.walks.length)];
  if(sim.random()<.5)walk=walk.reverse;
  const a={kind:'pedestrian',walk,progress:walk.length*sim.random(),waiting:false,desired:1.05+sim.random()*.65,speed:0};
  sim.walking.place(a,sim.city);
  if(!initial && Math.hypot(sim.ego.x-a.x,sim.ego.z-a.z)<70)return null;
  return a;
}
function newVehicle(sim,source,bike,initial){
  if(!source)return null;
  const {e,lo,hi}=source;
  if(bike && (fast(e)||e.road.tunnel||e.road.kind.endsWith('_link')))return null;
  const t=(lo+(hi-lo)*sim.random())/e.length;
  // Don't seed the middle of an intersection or overlap a stop line.
  const roll=sim.random();
  const kind=bike?'bike':major(e)&&roll<.026?'bus':roll<.15?'van':'car';
  const junctionMargin=halfLength[kind]+Math.min(8,roadWidth(e.road)/2)+.6;
  const nearControl=(n,gap)=>gap<(n.isJunction?junctionMargin:n.crossing?halfLength[kind]+2:0);
  if(nearControl(e.a,t*e.length)||nearControl(e.b,(1-t)*e.length))return null;
  const bumper=halfLength[kind];
  const toLine=e.light?(e.light.t-t)*e.length-bumper:Infinity;
  if(toLine<.7 || (e.a.controller&&e.a.controller===e.b.controller))return null;
  const lanes=allowedLanes(e,kind).filter(l=>laneFits(e,t,l));
  if(!lanes.length)return null;
  const lane=kind==='bus'?lanes.at(-1):lanes[Math.floor(sim.random()*lanes.length)];
  const offset=bike?bikeOffset(e):laneOffset(e,lane),[x,z]=pointAt(e,t,offset);
  const posted=speedLimit(e.road)/MPH;
  const desired=bike?3.6+sim.random()*2.2:posted*(.78+sim.random()*.24);
  const speed=Math.min(desired,initial && signalState(e,sim.signalTime)==='red'?Math.max(0,(toLine-.7)*.55):desired);
  return {kind,edge:e,t,x,z,y:sim.city.roadElevation(e.road,x,z),yaw:e.yaw,lane,offset,speed,desired,plan:[],deadEnd:false,decisionAt:0,mergeAt:sim.elapsed+sim.random()*.8,cruise:desired,cruiseRatio:desired/posted};
}
export function populate(sim){
  const {x,z}=sim.ego,base=presets[sim.density],targets=sim.population,initial=!sim.sources;
  const preset=targets?{...base,motors:targets.vehicles,near:Math.min(base.near,targets.vehicles),
    peds:targets.pedestrians,bikes:targets.bicycles}:base;
  if(!preset.motors&&!preset.peds&&!preset.bikes){sim.actors=[];sim.sources=null;sim.policies.clear();return;}
  if(initial||Math.hypot(sim.sources.x-x,sim.sources.z-z)>38)sim.sources=new Sources(sim);
  const src=sim.sources;
  sim.actors=sim.actors.filter(a=>Math.hypot(a.x-x,a.z-z)<248 && !(a.deadEnd&&Math.hypot(a.x-x,a.z-z)>92));
  const counts={motors:0,peds:0,bikes:0,near:0};
  const category=a=>isMotor(a)?'motors':a.kind==='bike'?'bikes':'peds';
  for(const a of sim.actors){counts[category(a)]++;if(isMotor(a)&&Math.hypot(a.x-x,a.z-z)<62)counts.near++;}
  // Retire excess traffic at the edge of the scene after a density change.
  sim.actors=sim.actors.filter(a=>{
    const cat=category(a);
    if(counts[cat]>preset[cat]&&Math.hypot(a.x-x,a.z-z)>95){counts[cat]--;return false;}
    return true;
  });
  const add=a=>{
    if(!a||!clearSpawn(sim,a))return false;
    a.id='npc-'+sim.nextId++;a.color=colors[Math.floor(sim.random()*colors.length)];
    a.brake=0;a.indicator='off';a.intent=null;
    sim.surfaces.fitVehicle(a,a.kind);
    sim.actors.push(a);counts[category(a)]++;
    if(isMotor(a)&&Math.hypot(a.x-x,a.z-z)<62)counts.near++;
    return true;
  };
  // Reserve some existing motor demand for drivers travelling ahead of us.
  // The usual inbound perimeter sends traffic toward the center of the scene,
  // so cars moving in the ego's direction mostly enter behind it.
  const throughTarget=Math.min(Math.ceil(preset.near*.55),Math.floor(preset.motors*.20));
  const replenish=!initial && sim.elapsed>=sim.feedAt;
  if(replenish)sim.feedAt=sim.elapsed+.8;
  if(throughTarget && (initial||replenish)){
    const road=throughRoad(sim),path=[...road.edges.keys()];
    const ahead=a=>{
      if(!road.edges.has(a.edge))return false;
      const station=road.edges.get(a.edge)+a.t*a.edge.length;
      return station>0 && station<228;
    };
    let count=sim.actors.filter(a=>isMotor(a)&&ahead(a)).length;
    const sources=initial?road.initial:road.inlets;
    const attempts=initial?throughTarget*12:12;
    for(let i=0;i<attempts && count<throughTarget && sources.length;i++){
      const source=chooseWeighted(sources,()=>sim.random());
      const a=newVehicle(sim,source,false,initial);
      if(!a || (!initial && (Math.hypot(a.x-x,a.z-z)<155 || Math.hypot(a.x-x,a.z-z)>240)))continue;
      let retire=-1;
      if(counts.motors>=preset.motors){
        retire=sim.actors.findIndex(b=>isMotor(b)&&!ahead(b)&&Math.hypot(b.x-x,b.z-z)>168&&
          (b.x-x)*Math.sin(b.yaw)+(b.z-z)*Math.cos(b.yaw)>0);
        if(retire<0)break;
      }
      if(!add(a))continue;
      a.plan=path.slice(path.indexOf(a.edge)+1);
      if(retire>=0){sim.actors.splice(retire,1);counts.motors--;}
      count++;
      if(!initial)break;
    }
  }
  const budget=initial?preset.motors*11:60;
  for(let i=0;i<budget&&counts.motors<preset.motors;i++){
    const local=initial && counts.near<preset.near && i<preset.near*12;
    const list=initial?(local?src.local:src.region):src.inlets;
    const s=chooseWeighted(list,()=>sim.random());
    add(newVehicle(sim,s,false,initial));
  }
  if(replenish && counts.near<preset.near*.75){
    const inlets=src.inlets.filter(s=>s.same);
    if(inlets.length){
      const source=inlets[Math.floor(sim.random()*inlets.length)];
      const car=newVehicle(sim,source,false,false);
      const retire=sim.actors.findIndex(b=>isMotor(b)&&Math.hypot(b.x-x,b.z-z)>148&&
        (b.x-x)*Math.sin(b.yaw)+(b.z-z)*Math.cos(b.yaw)>0);
      if(retire>=0 && add(car)){sim.actors.splice(retire,1);counts.motors--;}
    }
  }
  for(let i=0;i<(initial?100:12)&&counts.bikes<preset.bikes;i++){
    const s=chooseWeighted(initial?src.region:src.inlets,()=>sim.random());add(newVehicle(sim,s,true,initial));
  }
  for(let i=0;i<(initial?160:15)&&counts.peds<preset.peds;i++)add(newWalker(sim,src,initial));
  const active=new Set(sim.actors.map(a=>a.id));
  for(const id of sim.policies.keys())if(!active.has(id))sim.policies.delete(id);
}
const cellKey=(x,z)=>x+','+z;
export class TrafficGrid{
  cells=new Map();
  update(sim){
    this.cells.clear();
    const insert=a=>{
      const k=cellKey(Math.floor(a.x/30),Math.floor(a.z/30));
      if(!this.cells.has(k))this.cells.set(k,[]);
      this.cells.get(k).push(a);
    };
    insert(sim.ego);
    for(const actor of sim.actors){
      insert(actor);
      const frame=actor.injury?.bicycle?.obstacle;
      if(frame)insert(frame);
    }
  }
  *near(x,z,radius=30){
    const cells=Math.ceil(radius/30),gx=Math.floor(x/30),gz=Math.floor(z/30);
    for(let i=gx-cells;i<=gx+cells;i++)for(let j=gz-cells;j<=gz+cells;j++){
      const actors=this.cells.get(cellKey(i,j));if(actors)yield* actors;
    }
  }
}
function chooseExit(sim,a,edge){
  const choices=edge.b.out.filter(o=>o.b!==edge.a && o.road.kind!=='service' && allowedLanes(o,a.kind).length && (
    a.kind==='bike' ? !fast(o)&&(!o.road.tunnel||o.road.bikeTunnel) : sim.net.turnAllowed(edge,o)
  ));
  if(!choices.length)return null;
  const turn=a.intent?.turn;
  const wanted=turn==='right'?-Math.PI/2:turn==='left'?Math.PI/2:0;
  let best=null,score=Infinity;
  for(const o of choices){
    const delta=Math.abs(wrap(o.yaw-edge.yaw-wanted));
    const cost=delta+(sim.random()*(turn ? .22 : 2.0))+(o.road.name===edge.road.name&&!turn?-.45:0);
    if(cost<score){best=o;score=cost;}
  }
  return best;
}
function roadAhead(sim,a){
  const result=[{e:a.edge,gap:(1-a.t)*a.edge.length}];
  let {e,gap}=result[0],i=0;
  const lookahead=Math.max(55,a.speed*5+18);
  while(gap<lookahead&&i<40){
    const next=a.plan[i]||chooseExit(sim,a,e);if(!next)break;
    a.plan[i++]=next;gap+=next.length;e=next;result.push({e,gap});
  }
  return result;
}

const turnOptions=new WeakMap();
function turningOption(net,entry,exit,kind,angle){
  // Geometry, restrictions and bus-lane permissions are static for this map.
  let exits=turnOptions.get(entry);
  if(!exits){exits=new WeakMap();turnOptions.set(entry,exits);}
  let options=exits.get(exit);
  if(!options){options=new Map();exits.set(exit,options);}
  if(options.has(kind))return options.get(kind);
  const lanes=allowedLanes(entry,kind).filter(lane=>laneFits(entry,1,lane,vehicleFootprint(kind).width+.3));
  let through=null,best=.9;
  for(const other of entry.b.out){
    const alignment=Math.cos(other.yaw-entry.yaw);
    if(alignment<=best||!other.drivable||other===exit||other.b===entry.a||other.road.kind==='service'||
      !allowedLanes(other,kind).length||!net.turnAllowed(entry,other))continue;
    through=other;best=alignment;
  }
  // Where the whole carriageway bends, all of its through lanes may turn.
  const option=through&&lanes.length>1?{through,lane:angle<0?lanes.at(-1):lanes[0]}:null;
  options.set(kind,option);return option;
}
function prepareTurn(sim,a,ahead){
  if(a===sim.ego||!isMotor(a))return null;
  for(let i=0;i+1<ahead.length;i++){
    const {e,gap}=ahead[i],exit=ahead[i+1].e;
    if(!e.b.isJunction)continue;
    const angle=wrap(exit.yaw-e.yaw);
    if(Math.abs(angle)<.56)continue;
    const option=turningOption(sim.net,e,exit,a.kind,angle);
    if(!option)return null;
    const {lane,through}=option;
    if(a.lane===lane&&!a.merge)return lane;
    const changing=a.merge?.to===lane;
    const timeNeeded=changing?Math.max(0,a.merge.start-sim.elapsed)+2.6*(1-a.merge.progress):3.2;
    const roomNeeded=(halfLength[a.kind]+2)+Math.max(a.speed*timeNeeded,
      changing?a.merge.distance*(1-a.merge.progress):7);
    if(gap>roomNeeded)return lane;
    // A driver who missed the turning lane takes the legal through exit.
    // Cutting across the vehicle beside it can block both lanes indefinitely.
    a.plan.splice(i,a.plan.length-i,through);
    ahead.splice(0,ahead.length,...roadAhead(sim,a));
    return null;
  }
  return null;
}

// A driver on a side street waits outside the entire priority carriageway.
// OSM often splits the main approach into several short geometry edges.
const priorityArms=new WeakMap();
function signedApproach(edge){
  // A mapped stop sign is often upstream of the node where the roads meet.
  let distance=0;
  while((distance+=edge.length)<=45){
    if(edge.a.isJunction||edge.a.signal)break;
    if(edge.a.stop)return true;
    const previous=edge.a.in.find(e=>e.a!==edge.b&&e.road.name===edge.road.name);
    if(!previous)break;
    edge=previous;
  }
  return false;
}
function blockedTurnExit(a,approach,exit,near){
  // A gap in moving traffic is useful only if the whole turning vehicle
  // can fit beyond the junction when the receiving queue stops again.
  const lane=nearestLane(entryLanes(exit,a.kind),a.lane);
  const [x,z]=pointAt(exit,0,a.kind==='bike'?bikeOffset(exit):laneOffset(exit,lane));
  const body=vehicleFootprint(a.kind);
  const clear=roadWidth(approach.road)/2+body.length+stoppedQueueGap;
  return near.some(b=>{
    if(!b.edge||b.injury?.body)return false;
    const other=vehicleFootprint(b.kind??'ego');
    if(!other)return false;
    // The front axle can enter the exit before the turning body lines up.
    if(b.edge===exit&&b.lane===lane&&b.t*exit.length-other.length/2<clear)return true;
    if(Math.cos(b.yaw-exit.yaw)<.78)return false;
    const dx=b.x-x,dz=b.z-z;
    const along=dx*exit.ux+dz*exit.uz,side=Math.abs(dx*exit.uz-dz*exit.ux);
    const overlap=(body.width+other.width)/2+.15;
    return side<overlap&&along>=0&&along-other.length/2<clear;
  });
}
function opposingRightTurn(a,approach,exit,near){
  if(!isMotor(a)||!exit||wrap(exit.yaw-approach.yaw)<=.35)return false;
  const target=nearestLane(entryLanes(exit,a.kind),a.lane);
  return near.some(b=>{
    const e=b.edge;
    if(!e||!isMotor(b)||b.injury?.body||e.b!==approach.b||b.plan?.[0]!==exit)return false;
    if(Math.cos(e.yaw-approach.yaw)>-.75||wrap(exit.yaw-e.yaw)>=-.35||
      nearestLane(entryLanes(exit,b.kind),b.lane)!==target)return false;
    // Both approaches can be stopped for the same through traffic. When
    // it clears, the left turn yields to the opposing right into its lane.
    const sine=Math.abs(e.ux*exit.uz-e.uz*exit.ux);
    const toCurb=roadWidth(exit.road)/2/Math.max(.3,sine)+halfLength[b.kind]+2;
    return (1-b.t)*e.length<=toCurb+Math.max(0,b.speed)*3;
  });
}
function continuesThrough(edge){
  return edge.b.out.some(next=>next.drivable&&next.b!==edge.a&&
    (edge.road===next.road||edge.road.name&&edge.road.name===next.road.name)&&
    next.ux*edge.ux+next.uz*edge.uz>.85);
}
function priorityGap(a,approach,gap,near,exit){
  const node=approach.b,body=halfLength[a.kind];
  if(!node.isJunction||node.controller||node.signal||gap>45)return Infinity;
  let junction=priorityArms.get(approach);
  if(!junction){
    const arms=[];
    const signed=signedApproach(approach);
    // Two residential roads can have equal map rank. At a T, allow through
    // traffic to clear before turning in from the road that ends here.
    const armsAtNode=new Set([...node.in.map(e=>e.a),...node.out.map(e=>e.b)]);
    const sideOfT=armsAtNode.size===3&&!continuesThrough(approach);
    for(const arm of node.in){
      const sine=Math.abs(approach.ux*arm.uz-approach.uz*arm.ux);
      if(!arm.drivable||sine<.4||signedApproach(arm))continue;
      if(!signed&&(major(approach)||!major(arm))&&!(sideOfT&&continuesThrough(arm)))continue;
      const half=roadWidth(arm.road)/2,nx=-arm.uz,nz=arm.ux;
      const side=-Math.sign(approach.ux*nx+approach.uz*nz);
      const curb=pointAt(arm,1,side*half);
      arms.push({arm,half,setback:half/sine,sine,nx:nx*side,nz:nz*side,curb});
    }
    junction={arms,setbacks:new Map()};
    priorityArms.set(approach,junction);
  }
  const {arms,setbacks}=junction;
  if(!arms.length)return Infinity;
  const laneKey=a.kind+':'+a.lane;
  if(!setbacks.has(laneKey)){
    const profile=vehicleFootprint(a.kind);
    const offset=a.kind==='bike'?bikeOffset(approach):laneOffset(approach,a.lane);
    const end=pointAt(approach,1,offset);
    // At an oblique junction the approach lane is offset from its way node.
    // One stop position clears every priority arm, even when the next
    // arriving rider or car comes from the other direction.
    const required=arms.map(({arm,setback,sine,nx,nz,curb})=>{
      const fromCurb=(end[0]-curb[0])*nx+(end[1]-curb[1])*nz;
      const cosine=Math.abs(approach.ux*arm.ux+approach.uz*arm.uz);
      const nose=profile.length/2*sine+profile.width/2*cosine;
      return Math.max(body+setback+.8,(nose+.8-fromCurb)/sine);
    });
    setbacks.set(laneKey,Math.max(...required));
  }
  const hold=gap-setbacks.get(laneKey);
  if(hold>=-.5&&opposingRightTurn(a,approach,exit,near))return Math.max(0,hold);
  for(const {arm,half,setback} of arms){
    // A rider's center can enter the intersection before their turning arc
    // reaches the far shoulder. A through car's rear still occupies that arc.
    const joinsLane=a.kind==='bike'&&exit&&arm.ux*exit.ux+arm.uz*exit.uz>.83;
    if(hold<-.5&&!joinsLane)continue;
    if(exit&&hold>=-.5&&arm.ux*exit.ux+arm.uz*exit.uz>.83&&blockedTurnExit(a,approach,exit,near))
      return Math.max(0,hold);
    const crossingTime=1.2+(2*setback+2*body)/Math.max(3.5,Math.min(7,a.speed+2));
    for(const b of near){
      if(!b.edge||b.injury?.body)continue;
      const alignment=Math.sin(b.yaw)*arm.ux+Math.cos(b.yaw)*arm.uz;
      if(alignment<.78)continue;
      const dx=node.x-b.x,dz=node.z-b.z;
      const along=dx*arm.ux+dz*arm.uz,side=Math.abs(dx*arm.uz-dz*arm.ux);
      if(side>half+1.0)continue;
      const vehicleHalf=halfLength[b.kind]??2.33;
      // Include the tail of a vehicle still clearing the crossing. A car
      // waiting well back from it does not reserve the junction indefinitely.
      const window=roadWidth(approach.road)/2+vehicleHalf+.6;
      if(along>=-window&&along<=window+Math.max(0,b.speed)*crossingTime)return Math.max(0,hold);
    }
  }
  return Infinity;
}
function signalPassage(line,driver,ahead,index,lane){
  const path=[];
  for(let i=index;i<ahead.length;i++){
    const e=ahead[i].e,start=i===index?line.t:0;
    const leaving=e.a.controller===line.control&&e.b.controller!==line.control;
    const end=leaving?Math.min(1,(halfLength[driver.kind]+2)/e.length):1;
    const offset=driver.kind==='bike'?bikeOffset(e):laneOffset(e,Math.min(lane,laneCount(e)-1));
    const steps=Math.max(1,Math.ceil((end-start)*e.length/3));
    for(let j=0;j<=steps;j++)path.push(pointAt(e,start+(end-start)*j/steps,offset));
    if(leaving)break;
  }
  return path;
}
function crossingStillOccupied(line,near,driver,ahead,index){
  const control=line.control,approach=line.entry;
  let paths;
  return near.some(b=>{
    const edge=b.edge;
    if(!edge||b.injury?.body)return false;
    const other=edge.signalApproach;
    const committed=other?.control===control&&(edge!==other.edge||b.t>other.t);
    // When the bar is upstream on a separate OSM edge, a driver can still
    // be approaching the merge after its signal has changed. Give it the
    // receiving space before releasing the newly green, converging arm.
    if(committed&&other.entry.b===approach.b&&other.entry.a!==approach.a&&
       other.entry.ux*approach.ux+other.entry.uz*approach.uz>.5)return true;
    if(b.speed>2.2)return false;
    const alignment=Math.sin(b.yaw)*approach.ux+Math.cos(b.yaw)*approach.uz;
    if(Math.abs(alignment)>.83)return false;
    const internal=edge.a.controller===control?
      edge.b.controller===control||b.t*edge.length<(halfLength[b.kind]??2.33):
      committed;
    if(!internal)return false;
    // Linked junctions can share a phase. A queue on a different arm only
    // holds this green if it occupies the driver's actual route through it.
    if(!paths){
      paths=[signalPassage(line,driver,ahead,index,driver.lane)];
      if(driver.merge)paths.push(signalPassage(line,driver,ahead,index,driver.merge.to));
    }
    return paths.some(path=>path.some((p,i)=>i>0&&blocksLanePassage(path[i-1],p,driver,b)));
  });
}

// A green light can release a rider from the same stop bar as a turning
// driver. Leave the rider's path open before crossing the right shoulder.
function rightTurnRiderGap(driver,ahead,index,near){
  const {e:entry,gap}=ahead[index],node=entry.b;
  const setback=Math.max(4,Math.min(12,entry.segment.trim[entry.forward?1:0]))+halfLength[driver.kind];
  const hold=gap-setback;
  if(hold<-.5)return Infinity;
  const clearIn=1+(gap+halfLength[driver.kind]+3)/Math.max(3,Math.min(6,driver.speed+1.5));
  for(const rider of near){
    if(rider.kind!=='bike'||rider.injury||!rider.edge)continue;
    if(rider.edge.a===node&&rider.t*rider.edge.length<3.5){
      const exit=ahead[index+1].e,lane=nearestLane(entryLanes(exit,driver.kind),driver.lane);
      const from=pointAt(entry,1,laneOffset(entry,driver.lane));
      const to=pointAt(exit,Math.min(1,7/exit.length),laneOffset(exit,lane));
      if(blocksLanePassage(from,to,driver,rider))return Math.max(0,hold);
    }
    // Follow the rider's actual approach, including map fragments already
    // behind the driver. A rider exiting before this turn does not conflict.
    const look=Math.min(32,1+Math.max(2.3,rider.speed)*clearIn);
    let edge=rider.edge,toTurn=(1-rider.t)*edge.length;
    for(const next of rider.plan??[]){
      if(edge===entry||toTurn>look)break;
      edge=next;toTurn+=edge.length;
    }
    if(edge===entry&&toTurn<=look)return Math.max(0,hold);
  }
  return Infinity;
}
function decide(sim,a){
  const e=a.edge,ahead=roadAhead(sim,a);
  const turningLane=prepareTurn(sim,a,ahead);
  const near=[...sim.neighbors(a.x,a.z,Math.max(60,a.speed*4))].filter(b=>b!==a&&Math.abs(b.y-a.y)<2.7);
  const body=halfLength[a.kind],headway=presets[sim.density].headway;
  let desired=a.kind==='bike'?a.desired:speedLimit(e.road)/MPH*a.cruiseRatio;
  desired*=a.intent?.pace??1;
  let stopDistance=Infinity;
  a.indicator='off';
  for(const [i,{e:segment,gap}] of ahead.entries()){
    const node=segment.b,line=segment.light;
    stopDistance=Math.min(stopDistance,priorityGap(a,segment,gap,near,ahead[i+1]?.e));
    if(line){
      const distance=gap-(1-line.t)*segment.length-body;
      const state=signalState(segment,sim.signalTime);
      let choice=a.yellowChoices?.get(line);
      if(choice&&sim.elapsed>=choice.until){a.yellowChoices.delete(line);choice=null;}
      if(state==='amber'&&!choice){
        // Decide once per cycle using reaction and comfortable braking distance.
        choice={go:a.speed>.3&&distance<a.speed*.6+a.speed*a.speed/7+.7,until:clearanceEnds(line,sim.signalTime)-sim.signalOffset};
        (a.yellowChoices??=new Map()).set(line,choice);
      }
      // A queue can force a committed driver to stop before the bar.
      if(choice&&a.speed<.1&&distance>.1)choice.go=false;
      // A new green can start while a driver from the previous phase still
      // occupies the intersection. Leave its exit open from behind our bar.
      if(distance>=-.03&&((state!=='green'&&!choice?.go)||crossingStillOccupied(line,near,a,ahead,i)))
        stopDistance=Math.min(stopDistance,distance-.7);
    }
    let stop=false;
    let setback=node.isJunction?Math.min(9,roadWidth(segment.road)/2+1):.7;
    for(const m of segment.crosswalks||[]){
      if(m.occupied || (!m.signalized&&m.waiting)){stop=true;setback=Math.max(setback,2.05);}
    }
    if(node.stop&&!node.signal && a.cleared!==node){
      stop=true;
      if(gap<=setback+body+1.9&&a.speed<.65){
        a.stopSince??=sim.elapsed;
        if(sim.elapsed-a.stopSince>=1){a.cleared=node;a.stopSince=null;}
      }
    }
    if(stop)stopDistance=Math.min(stopDistance,gap-setback-body-.7);
    const next=ahead[i+1]?.e;
    if(next && Math.abs(wrap(next.yaw-segment.yaw))>.56 && gap<31 && segment.b.isJunction){
      const angle=wrap(next.yaw-segment.yaw);a.indicator=angle<0?'right':'left';
      if(angle<0&&isMotor(a))stopDistance=Math.min(stopDistance,rightTurnRiderGap(a,ahead,i,near));
      if(angle>0&&node.controller){
        // A circular green is permissive for a left turn. Yield to approaching
        // opposing traffic until there is time to cross its lanes.
        const yieldTo=near.some(b=>{
          if(!b.edge||b.speed<.6||Math.cos(b.yaw-segment.yaw)>-.82)return false;
          const dx=node.x-b.x,dz=node.z-b.z,ux=Math.sin(b.yaw),uz=Math.cos(b.yaw);
          const along=dx*ux+dz*uz;
          return along>0&&along<b.speed*3.2+3&&Math.abs(dx*uz-dz*ux)<roadWidth(segment.road);
        });
        if(yieldTo)stopDistance=Math.min(stopDistance,Math.max(0,gap-body-1));
      }
      desired=Math.min(desired,Math.sqrt(4.2**2+3.6*Math.max(0,gap-3)));break;
    }
  }
  for(const other of near){
    const dot=Math.cos(other.yaw-e.yaw);
    if(!e.b.signal&&e.b.isJunction&&a.t<1 && other.id && Math.abs(dot)<.63){
      const gap=(1-a.t)*e.length;
      if(gap>body+1&&gap<body+10&&Math.hypot(other.x-e.b.x,other.z-e.b.z)<5 && other.speed>1)stopDistance=Math.min(stopDistance,gap-body-1.2);
    }
  }
  const lane=laneDecision(sim,a,ahead,near,desired,headway,stopDistance,turningLane);
  a.cruise=lane.speed;a.stopDistance=Math.max(0,Math.min(stopDistance,lane.gap));a.decisionAt=sim.elapsed+.10;
}
export function drive(sim,a,dt){
  if(a.deadEnd){a.speed=0;a.brake=1;return;}
  if(sim.elapsed>=a.decisionAt)decide(sim,a);
  const stopSpeed=Math.sqrt(2*3.5*(a.stopDistance??Infinity));
  const target=Math.min(a.cruise,stopSpeed);
  const previousSpeed=a.speed;
  const rate=target<previousSpeed-.16?5.5:1.95;
  a.speed=move(previousSpeed,target,dt*rate);
  const travel=Math.min(a.speed*dt,a.stopDistance??Infinity);
  if(travel<a.speed*dt)a.speed=travel/dt;
  // Keep the lamps steady between traffic decisions and while holding a stop.
  if(a.speed<previousSpeed-1e-6||target<=.05)a.brakeUntil=sim.elapsed+.35;
  else if(a.speed>previousSpeed+1e-6)a.brakeUntil=sim.elapsed;
  a.brake=sim.elapsed<(a.brakeUntil??0)?1:0;
  if(travel<=0)return;
  const ego=sim.ego;
  if(a!==ego&&a.kind!=='bike'&&Math.abs(a.y-ego.y)<2.7&&Math.hypot(a.x-ego.x,a.z-ego.z)<12){
    // Preview the lane transition too. A rejected pose must not consume a
    // route edge or advance a merge the vehicle did not physically make.
    const next={...a,merge:a.merge&&{...a.merge},plan:[...a.plan],
      yellowChoices:a.yellowChoices&&new Map(a.yellowChoices)};
    advanceInLane(sim,next,travel,dt);
    if(entersEgoClearance(a,next,ego)){
      a.speed=0;a.brake=1;a.brakeUntil=sim.elapsed+.35;
    }else Object.assign(a,next);
    return;
  }
  advanceInLane(sim,a,travel,dt);
}

// Offset lane centrelines at a shallow fork can meet several metres beyond
// the map node. Steering at the start of the new way would swing into the
// opposite lane first. Join the actual lane tangents inside the fork.
function forkConnection(entry,offset,exit,targetOffset,kind=null){
  if(!entry.b.isJunction)return null;
  const start=pointAt(entry,1,offset),prior=pointAt(entry,Math.max(0,1-1/entry.length),offset);
  const node=pointAt(exit,0,targetOffset);
  if(Math.hypot(node[0]-start[0],node[1]-start[1])<.5)return null;
  const next=pointAt(exit,Math.min(1,1/exit.length),targetOffset);
  const ax=start[0]-prior[0],az=start[1]-prior[1],bx=next[0]-node[0],bz=next[1]-node[1];
  const lengths=Math.hypot(ax,az)*Math.hypot(bx,bz),cross=ax*bz-az*bx;
  const dot=ax*bx+az*bz;
  if(lengths<.01||Math.abs(cross)<.06*lengths||dot<(kind?-.5:.5)*lengths)return null;
  const dx=node[0]-start[0],dz=node[1]-start[1];
  const alongEntry=(dx*bz-dz*bx)/cross,alongExit=(dx*az-dz*ax)/cross;
  const station=alongExit*Math.hypot(bx,bz);
  if(kind){
    // The inside lane tangents intersect before the way node. Driving to
    // that node first swings the vehicle back toward through traffic.
    const cornerAt=entry.length+alongEntry*Math.hypot(ax,az);
    if(cross<=0||alongEntry>=0||station<=0||cornerAt<=0)return null;
    if(kind!=='bike'){
      const angle=Math.atan2(cross,dot),tangent=Math.tan(angle/2);
      const [rear,front]=vehicleFootprint(kind).axles;
      const minRadius=(front-rear)/Math.tan(Math.PI/6);
      const reach=Math.min(tangent*(minRadius+1),cornerAt,exit.length-station);
      const radius=reach/tangent;
      if(radius<minRadius||angle<.5)return null;
      const length=Math.hypot(ax,az),ux=ax/length,uz=az/length;
      const before=entry.length-cornerAt+reach,distance=station+reach;
      const start=pointAt(entry,1-before/entry.length,offset);
      const turn={entry,angle,radius,start,ux,uz,before,distance,leaveAt:entry.length-before,
        span:before+distance,arcLength:angle*radius,dx:0,dz:0};
      const end=pointAt(exit,distance/exit.length,targetOffset),ideal=turnPoint(turn,1);
      turn.dx=end[0]-ideal[0];turn.dz=end[1]-ideal[1];
      if(Math.hypot(turn.dx,turn.dz)>.3)return null;
      return turnFitsPavement(turn,exit,kind)?turn:null;
    }
    const reach=Math.min(station,3.5,cornerAt,exit.length-station);
    if(reach<.25)return null;
    const leaveAt=cornerAt-reach,distance=station+reach;
    const begin=pointAt(entry,leaveAt/entry.length,offset);
    const corner=[start[0]+alongEntry*ax,start[1]+alongEntry*az];
    const end=pointAt(exit,distance/exit.length,targetOffset);
    // Measure the curved shoulder so the rider covers it at riding speed.
    let previous=begin,arc=0;
    for(let i=1;i<=8;i++){
      const u=i/8,v=1-u;
      const p=begin.map((x,k)=>v*v*x+2*u*v*corner[k]+u*u*end[k]);
      arc+=Math.hypot(p[0]-previous[0],p[1]-previous[1]);previous=p;
    }
    return {start:begin,corner,end,leaveAt,enterAt:Math.max(0,distance-arc),distance};
  }
  if(alongEntry<=0||station<=0||station>Math.min(12,exit.length*.65))return null;
  const distance=Math.min(2*station,exit.length);
  return {start,corner:[start[0]+alongEntry*ax,start[1]+alongEntry*az],
    end:pointAt(exit,distance/exit.length,targetOffset),distance};
}

const bicycleCorners=new WeakMap();
function bicycleCorner(entry,exit){
  if(!exit||!entry.b.isJunction||entry.light||entry.b.controller||entry.b.signal||
    entry.b.stop||entry.crosswalks?.length)return null;
  let exits=bicycleCorners.get(entry);
  if(!exits){exits=new WeakMap();bicycleCorners.set(entry,exits);}
  if(!exits.has(exit))exits.set(exit,forkConnection(entry,bikeOffset(entry),exit,bikeOffset(exit),'bike'));
  return exits.get(exit);
}

function turnPoint(turn,u){
  const theta=u*turn.angle,along=turn.radius*Math.sin(theta),right=turn.radius*(1-Math.cos(theta));
  const blend=u*u*(3-2*u);
  return [turn.start[0]+along*turn.ux-right*turn.uz+blend*turn.dx,
    turn.start[1]+along*turn.uz+right*turn.ux+blend*turn.dz];
}
const flatPavement=()=>0;
function turnFitsPavement(turn,exit,kind){
  const body=vehicleFootprint(kind),steps=Math.ceil(turn.arcLength);
  const entry=turn.entry;
  const surfaces=[entry,exit,...entry.a.in.filter(e=>e.ux*entry.ux+e.uz*entry.uz>.8),
    ...exit.b.out.filter(e=>e.ux*exit.ux+e.uz*exit.uz>.8)];
  for(let i=0;i<=steps;i++){
    const u=i/steps,[x,z]=turnPoint(turn,u),yaw=Math.atan2(turn.ux,turn.uz)-u*turn.angle;
    const ux=Math.sin(yaw),uz=Math.cos(yaw);
    for(const axle of body.axles)for(const side of [-1,1]){
      const px=x+axle*ux+side*uz*body.width/2,pz=z+axle*uz-side*ux*body.width/2;
      if(!surfaces.some(e=>pavementHeight(e,px,pz,flatPavement)!==null))return false;
    }
  }
  return true;
}
// Multi-node signalized intersections put the stop bar on an earlier
// approach. Inside the box, round the corner between the offset travel lanes.
const motorCorners=new WeakMap();
function insideMotorTurn(a,exit){
  const entry=a.edge,c=entry.b.controller;
  if(!c||entry.a.controller!==c||!entry.b.isJunction||!exit||entry.light||entry.crosswalks?.length||
    !vehicleFootprint(a.kind)?.axles||a.merge||Math.abs(a.offset-laneOffset(entry,a.lane))>.12)return null;
  let turns=motorCorners.get(entry);
  if(!turns){turns=new Map();motorCorners.set(entry,turns);}
  const key=exit.b.id+'/'+a.kind+'/'+a.lane;
  if(!turns.has(key)){
    const lane=nearestLane(entryLanes(exit,a.kind),a.lane);
    turns.set(key,forkConnection(entry,laneOffset(entry,a.lane),exit,laneOffset(exit,lane),a.kind));
  }
  return turns.get(key);
}
// Map metres driven on the arc to the stations used by traffic signs and
// lane occupancy. Either end can fall partway through a physics tick.
function advanceOnTurn(turn,station,travel){
  if(station+travel<=0||station>=turn.span)return station+travel;
  travel+=Math.min(0,station);
  const start=Math.max(0,station),left=(turn.span-start)*turn.arcLength/turn.span;
  return travel<=left?start+travel*turn.span/turn.arcLength:turn.span+travel-left;
}

function advanceInLane(sim,a,travel,dt){
  a.stopDistance-=travel;
  if(Number.isFinite(a.laneEnd))a.laneEnd-=travel;
  const entry=a.edge,station=a.t*entry.length;
  const outgoing=a.kind!=='bike'&&insideMotorTurn(a,a.plan[0]);
  const incoming=a.laneConnection?.arcLength?a.laneConnection:null;
  let progress=station+travel;
  if(incoming&&station<incoming.distance)progress=advanceOnTurn(incoming,station+incoming.before,travel)-incoming.before;
  else if(outgoing)progress=outgoing.leaveAt+advanceOnTurn(outgoing,station-outgoing.leaveAt,travel);
  let corner=a.kind==='bike'&&bicycleCorner(a.edge,a.plan[0]);
  if(corner&&progress>=corner.leaveAt){
    progress+=a.edge.length-corner.leaveAt+corner.enterAt;
  }else corner=null;
  while(progress>=a.edge.length){
    progress-=a.edge.length;
    const next=a.plan.shift()||chooseExit(sim,a,a.edge);
    if(!next){a.t=1;a.speed=0;a.brake=1;a.deadEnd=true;return;}
    if(a.edge.light)a.yellowChoices?.delete(a.edge.light);
    const lanes=entryLanes(next,a.kind);
    const lane=nearestLane(lanes,a.lane);
    a.laneConnection=corner||(a.edge===entry&&outgoing)||(isMotor(a)&&!a.merge?forkConnection(a.edge,a.offset,next,laneOffset(next,lane)):null);
    corner=null;
    a.edge=next;a.requestedLane=null;a.lane=lane;
    if(a.merge&&(!lanes.includes(a.merge.to)||a.merge.to===a.lane))a.merge=null;
    a.decisionAt=0;
    if(a.cleared!==next.b)a.cleared=null;
  }
  const e=a.edge;a.t=progress/e.length;
  a.offset=moveInLane(a,e,travel,dt,sim.elapsed);
  let [x,z]=pointAt(e,a.t,a.offset);
  const join=a.laneConnection;
  if(join?.arcLength&&progress<join.distance){
    [x,z]=turnPoint(join,(join.before+progress)/join.span);
  }else if(e===entry&&outgoing&&progress>=outgoing.leaveAt){
    [x,z]=turnPoint(outgoing,(progress-outgoing.leaveAt)/outgoing.span);
  }else if(join&&progress<join.distance&&!a.merge){
    const begin=join.enterAt??0,u=(progress-begin)/(join.distance-begin),v=1-u;
    x=v*v*join.start[0]+2*u*v*join.corner[0]+u*u*join.end[0];
    z=v*v*join.start[1]+2*u*v*join.corner[1]+u*u*join.end[1];
  }else a.laneConnection=null;
  const dx=x-a.x,dz=z-a.z,length=Math.hypot(dx,dz);
  const ratio=length?Math.min(1,(travel*1.3+.015)/length):0;
  a.x+=dx*ratio;a.z+=dz*ratio;
  if(length>.01)a.yaw+=clamp(wrap(Math.atan2(dx,dz)-a.yaw),-dt*2.5,dt*2.5);
  a.y=sim.city.roadElevation(e.road,a.x,a.z);
}
