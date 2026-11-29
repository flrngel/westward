import {clamp, laneOffset, pointAt, roadWidth, speedLimit, MPH} from './road-utils.js';
import {allowedLanes,bikeOffset,laneCount,laneFits} from './road-profile.js';
import {signalState} from './network.js';

const wrap=a=>Math.atan2(Math.sin(a),Math.cos(a));
const move=(a,b,d)=>a+clamp(b-a,-d,d);
export const halfLength={bus:5.8,van:2.5,car:2.2,bike:.95,pedestrian:.32};
const colors=[0xdfdfd6,0x395868,0xa84838,0xabbaaf,0x7f786e,0x345950,0xc4a974,0x454b50];
const presets={
  quiet:{motors:38,near:5,peds:7,bikes:3,headway:1.85},
  city:{motors:106,near:15,peds:19,bikes:7,headway:1.45},
  rush:{motors:164,near:23,peds:28,bikes:10,headway:1.3},
};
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
      const circle=clipCircle(e,x,z,143);
      if(circle&&circle[0]>=0&&circle[0]<e.length)addWeight(this.inlets,{e,lo:circle[0],hi:circle[0],same},weight);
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
  const lanes=allowedLanes(e,kind).filter(l=>laneFits(e,t,l));
  if(!lanes.length)return null;
  const lane=kind==='bus'?lanes.at(-1):lanes[Math.floor(sim.random()*lanes.length)];
  const offset=bike?bikeOffset(e):laneOffset(e,lane),[x,z]=pointAt(e,t,offset);
  const posted=speedLimit(e.road)/MPH;
  const desired=bike?3.6+sim.random()*2.2:posted*(.78+sim.random()*.24);
  const speed=Math.min(desired,initial && signalState(e,sim.elapsed)==='red'?Math.max(0,((1-t)*e.length-halfLength[kind]-2)*.55):desired);
  return {kind,edge:e,t,x,z,y:sim.city.roadElevation(e.road,x,z),yaw:e.yaw,lane,offset,speed,desired,plan:[],deadEnd:false,decisionAt:0,mergeAt:sim.elapsed+8+sim.random()*13,cruise:desired,cruiseRatio:desired/posted};
}
export function populate(sim){
  const {x,z}=sim.ego,preset=presets[sim.density],initial=!sim.sources;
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
    sim.actors.push(a);counts[category(a)]++;
    if(isMotor(a)&&Math.hypot(a.x-x,a.z-z)<62)counts.near++;
    return true;
  };
  const budget=initial?preset.motors*11:60;
  for(let i=0;i<budget&&counts.motors<preset.motors;i++){
    const local=initial && counts.near<preset.near && i<preset.near*12;
    const list=initial?(local?src.local:src.region):src.inlets;
    const s=chooseWeighted(list,()=>sim.random());
    add(newVehicle(sim,s,false,initial));
  }
  // Keep the main corridor supplied even if parked queues on other streets
  // occupy the regional budget. Recycle only distant, outbound vehicles.
  if(!initial && counts.near<preset.near*.75 && sim.elapsed>sim.feedAt){
    sim.feedAt=sim.elapsed+.7;
    const inlets=src.inlets.filter(s=>s.same);
    if(inlets.length){
      const s=inlets[Math.floor(sim.random()*inlets.length)];
      const a=newVehicle(sim,s,false,false);
      const index=sim.actors.findIndex(b=>isMotor(b)&&Math.hypot(b.x-x,b.z-z)>148&&
        (b.x-x)*Math.sin(b.yaw)+(b.z-z)*Math.cos(b.yaw)>0);
      if(index>=0 && add(a))sim.actors.splice(index,1);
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
    for(const a of [sim.ego,...sim.actors]){
      const k=cellKey(Math.floor(a.x/30),Math.floor(a.z/30));
      if(!this.cells.has(k))this.cells.set(k,[]);
      this.cells.get(k).push(a);
    }
  }
  *near(x,z){
    const gx=Math.floor(x/30),gz=Math.floor(z/30);
    for(let i=gx-1;i<=gx+1;i++)for(let j=gz-1;j<=gz+1;j++){
      const actors=this.cells.get(cellKey(i,j));if(actors)yield* actors;
    }
  }
}
function chooseExit(sim,a,edge){
  const choices=edge.b.out.filter(o=>o.b!==edge.a && (a.kind==='bike'||sim.net.turnAllowed(edge,o)) && allowedLanes(o,a.kind).length && o.road.kind!=='service' && (a.kind!=='bike'||(!fast(o)&&!o.road.tunnel)));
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
  while(gap<55&&i<20){
    const next=a.plan[i]||chooseExit(sim,a,e);if(!next)break;
    a.plan[i++]=next;gap+=next.length;e=next;result.push({e,gap});
  }
  return result;
}
function decide(sim,a){
  const e=a.edge,near=[...sim.neighbors(a.x,a.z)],ahead=roadAhead(sim,a);
  const body=halfLength[a.kind],headway=presets[sim.density].headway;
  let desired=a.kind==='bike'?a.desired:speedLimit(e.road)/MPH*a.cruiseRatio;
  desired*=a.intent?.pace??1;
  let stopDistance=Infinity;
  a.indicator='off';
  for(const [i,{e:segment,gap}] of ahead.entries()){
    const node=segment.b,state=signalState(segment,sim.elapsed);
    let stop=state==='red'||(state==='amber'&&gap-body>a.speed*.5+a.speed*a.speed/9);
    let setback=node.isJunction?Math.min(9,roadWidth(segment.road)/2+1):.7;
    for(const m of segment.crosswalks||[]){
      if(m.occupied || (!m.signalized&&m.waiting) || (m.signalized&&state==='red')){stop=true;setback=Math.max(setback,2.05);}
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
      desired=Math.min(desired,Math.sqrt(4.2**2+3.6*Math.max(0,gap-3)));break;
    }
  }
  for(const other of near){
    if(other===a||Math.abs(other.y-a.y)>2.7)continue;
    const dx=other.x-a.x,dz=other.z-a.z,front=dx*e.ux+dz*e.uz,side=Math.abs(dx*e.uz-dz*e.ux);
    const dot=Math.cos(other.yaw-e.yaw);
    const width=other.kind==='pedestrian'?.95:other.kind==='bike'?1.2:1.85;
    if(front>0&&side<width && (dot>-.4||side<1.1)){
      const length=body+(halfLength[other.kind]||2.2)*Math.abs(dot)+.65;
      const gap=Math.max(0,front-length);
      desired=Math.min(desired,gap/headway,Math.sqrt(Math.max(0,other.speed*dot)**2+5*gap));
      stopDistance=Math.min(stopDistance,Math.max(0,gap-.1));
    }
    if(!e.b.signal&&e.b.isJunction&&a.t<1 && other.id && Math.abs(dot)<.63){
      const gap=(1-a.t)*e.length;
      if(gap>body+1&&gap<body+10&&Math.hypot(other.x-e.b.x,other.z-e.b.z)<5 && other.speed>1)stopDistance=Math.min(stopDistance,gap-body-1.2);
    }
  }
  // Lane changes require both a clear front gap and room for the following driver.
  if(a.kind==='car'&&sim.elapsed>=a.mergeAt && laneCount(e)>1&&ahead[0].gap>18&&a.indicator==='off'){
    a.mergeAt=sim.elapsed+9+sim.random()*17;
    const candidate=clamp(a.lane+(sim.random()<.5?-1:1),0,laneCount(e)-1),offset=laneOffset(e,candidate);
    const [px,pz]=pointAt(e,a.t,offset);
    if(candidate!==a.lane && allowedLanes(e,a.kind).includes(candidate) && laneFits(e,a.t,candidate) && !near.some(b=>b!==a && Math.abs(b.y-a.y)<2.7 && Math.abs((b.x-px)*e.uz-(b.z-pz)*e.ux)<2 && Math.abs((b.x-px)*e.ux+(b.z-pz)*e.uz)<8+Math.max(0,b.speed-a.speed)*1.5))a.lane=candidate;
  }
  a.cruise=desired;a.stopDistance=Math.max(0,stopDistance);a.decisionAt=sim.elapsed+.10;
}
export function drive(sim,a,dt){
  if(a.deadEnd){a.speed=0;a.brake=1;return;}
  if(sim.elapsed>=a.decisionAt)decide(sim,a);
  const stopSpeed=Math.sqrt(2*3.5*(a.stopDistance??Infinity));
  const target=Math.min(a.cruise,stopSpeed);
  a.brake=target<a.speed-.16?1:0;
  a.speed=move(a.speed,target,dt*(a.brake?5.5:1.95));
  const travel=Math.min(a.speed*dt,a.stopDistance??Infinity);
  if(travel<a.speed*dt)a.speed=travel/dt;
  a.stopDistance-=travel;
  if(travel<=0)return;
  let progress=a.t*a.edge.length+travel;
  while(progress>=a.edge.length){
    progress-=a.edge.length;
    const next=a.plan.shift()||chooseExit(sim,a,a.edge);
    if(!next){a.t=1;a.speed=0;a.deadEnd=true;return;}
    a.edge=next;
    const lanes=allowedLanes(next,a.kind);
    a.lane=lanes.reduce((best,l)=>Math.abs(l-a.lane)<Math.abs(best-a.lane)?l:best,lanes[0]);
    a.offset=a.kind==='bike'?bikeOffset(next):laneOffset(next,a.lane);a.decisionAt=0;
    if(a.cleared!==next.b)a.cleared=null;
  }
  const e=a.edge;a.t=progress/e.length;
  if(a.kind!=='bike' && !laneFits(e,Math.min(1,a.t+8/e.length),a.lane)){
    const through=allowedLanes(e,a.kind).filter(l=>laneFits(e,Math.min(1,a.t+8/e.length),l));
    if(through.length)a.lane=through.at(-1);
  }
  const targetOffset=a.kind==='bike'?bikeOffset(e):laneOffset(e,a.lane);
  if(Math.abs(targetOffset-a.offset)>.25)a.indicator=targetOffset>a.offset?'right':'left';
  a.offset=move(a.offset,targetOffset,dt*1.3);
  const [x,z]=pointAt(e,a.t,a.offset),dx=x-a.x,dz=z-a.z,length=Math.hypot(dx,dz);
  const ratio=length?Math.min(1,(travel*1.3+.015)/length):0;
  a.x+=dx*ratio;a.z+=dz*ratio;
  if(length>.01)a.yaw+=clamp(wrap(Math.atan2(dx,dz)-a.yaw),-dt*2.5,dt*2.5);
  a.y=sim.city.roadElevation(e.road,a.x,a.z);
}
