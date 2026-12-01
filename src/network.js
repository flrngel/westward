import {prepareRoadProfiles,allowedLanes,laneFits} from './road-profile.js';
import { project, pointAt, laneOffset, roadWidth, speedLimit } from './road-utils.js';

const gridKey=(x,z)=>Math.floor(x/120)+','+Math.floor(z/120);

export class Network {
  constructor(data) {
    const aliases=prepareRoadProfiles(data.roads);
    this.grid=new Map(); this.nodes=new Map(); this.edges=[]; this.controlled=[];
    const node=(id,p)=>{
      id=aliases.get(id)??id;
      if(!this.nodes.has(id)) this.nodes.set(id,{id,x:p[0],z:p[1],out:[],in:[]});
      return this.nodes.get(id);
    };
    for(const road of data.roads) {
      if(!/^(motorway|trunk|primary|secondary|tertiary)(_link)?$|^(residential|unclassified|living_street|service|road)$/.test(road.kind)) continue;
      for(let i=1;i<road.p.length;i++){
        const a=node(road.ids[i-1],road.p[i-1]), b=node(road.ids[i],road.p[i]);
        const length=Math.hypot(a.x-b.x,a.z-b.z);
        if(!road.segments[i-1]||!length)continue;
        const add=(s,t)=>{
          const dx=t.x-s.x,dz=t.z-s.z;
          const e={a:s,b:t,forward:s===a,segment:road.segments[i-1],dx,dz,length,ux:dx/length,uz:dz/length,yaw:Math.atan2(dx,dz),road};
          e.drivable=allowedLanes(e).length>0;
          e.seconds=length/(speedLimit(road)*.44704);
          s.out.push(e); t.in.push(e); this.edges.push(e);
          for(let x=Math.floor(Math.min(s.x,t.x)/120);x<=Math.floor(Math.max(s.x,t.x)/120);x++)
            for(let z=Math.floor(Math.min(s.z,t.z)/120);z<=Math.floor(Math.max(s.z,t.z)/120);z++){
              const k=x+','+z;
              if(!this.grid.has(k)) this.grid.set(k,[]);
              this.grid.get(k).push(e);
            }
        };
        if(road.oneway!==-1) add(a,b);
        if(road.oneway!==1) add(b,a);
      }
    }
    // Bridge rails are built lazily by rendering and physics. Supply the nearby
    // drivable surfaces once, including carriageways on different OSM ways.
    for(const edge of this.edges){
      const segment=edge.segment;
      if(!edge.road.bridge||segment.railNeighbors)continue;
      const found=new Map();
      const steps=Math.max(1,Math.ceil(edge.length/100));
      for(let i=0;i<=steps;i++){
        const t=i/steps;
        for(const other of this.nearby(edge.a.x+edge.dx*t,edge.a.z+edge.dz*t)){
          if(other.drivable&&other.segment!==segment)found.set(other.segment,other);
        }
      }
      segment.railNeighbors=[...found.values()];
    }
    for(const [id,canonical] of aliases)if(this.nodes.has(canonical))this.nodes.set(id,this.nodes.get(canonical));
    for(const [via,from,to,rule] of data.turnRestrictions||[]){
      const n=this.nodes.get(via);if(!n)continue;
      n.rules??=new Map();
      if(!n.rules.has(from))n.rules.set(from,[]);
      n.rules.get(from).push({to,rule});
    }
    for(const n of this.nodes.values()){
      n.isJunction=new Set([...n.in.map(e=>e.a.id),...n.out.map(e=>e.b.id)]).size>=3;
    }
    for(const [x,z] of data.stops||[]) {
      const hit=this.nearest(x,z);
      if(!hit || hit.dist>10)continue;
      const n=hit.t<.5?hit.e.a:hit.e.b;
      if(Math.hypot(n.x-x,n.z-z)<12)n.stop=true;
    }
    for(const [x,z] of data.signals) {
      const hit=this.nearest(x,z);
      if(!hit || hit.dist>14) continue;
      const n=hit.t<0.5?hit.e.a:hit.e.b;
      if(n.signal || Math.hypot(n.x-x,n.z-z)>15) continue;
      // Lift-span gates stay open to road traffic during ordinary bridge operation.
      if(!n.isJunction && n.in.every(e=>e.road.bridge && e.road.name==='Burnside Bridge'))continue;
      n.signal=true;
      this.controlled.push(n);
    }
  }
  nearby(x,z,r=1) {
    const result=new Set(), gx=Math.floor(x/120), gz=Math.floor(z/120);
    for(let i=gx-r;i<=gx+r;i++) for(let j=gz-r;j<=gz+r;j++)
      for(const e of this.grid.get(i+','+j)||[]) result.add(e);
    return [...result];
  }
  nearest(x,z,filter=()=>true,extra=()=>0) {
    let best=null;
    for(const e of this.grid.get(gridKey(x,z))||[]) {
      if(!filter(e)) continue;
      const hit=project(e,x,z), score=hit.dist+extra(e);
      if(!best||score<best.score) best={e,...hit,score};
    }
    if(best && best.score<12) return best;
    for(const e of this.nearby(x,z,2)) {
      if(!filter(e)) continue;
      const hit=project(e,x,z),score=hit.dist+extra(e);
      if(!best||score<best.score) best={e,...hit,score};
    }
    return best;
  }
  spawn(location){
    const [x,z]=location.point;
    let best=null;
    for(const e of this.nearby(x,z,2)){
      if(e.road.kind==='service'||(location.west&&e.dx>=0))continue;
      const hit=project(e,x,z);
      // Leave room for the whole car before a junction or crosswalk.
      const ends=[e.a,e.b].map(n=>n.isJunction||n.signal||n.stop||n.crossing?Math.min(10,roadWidth(e.road)/2+3)+2.4:2.4);
      if(ends[0]+ends[1]>=e.length)continue;
      const t=Math.max(ends[0]/e.length,Math.min(1-ends[1]/e.length,hit.t));
      const lanes=allowedLanes(e).filter(l=>laneFits(e,t,l));
      if(!lanes.length)continue;
      const lane=lanes.at(-1),[px,pz]=pointAt(e,t,laneOffset(e,lane));
      const score=Math.hypot(px-x,pz-z)+(location.street.test(e.road.name)?0:90);
      if(!best||score<best.score){
        const a=pointAt(e,Math.max(0,t-.01),laneOffset(e,lane)),b=pointAt(e,Math.min(1,t+.01),laneOffset(e,lane));
        best={x:px,z:pz,yaw:Math.atan2(b[0]-a[0],b[1]-a[1]),edge:e,t,score};
      }
    }
    if(!best)throw new Error('No drivable starting lane near '+location.label);
    return best;
  }
  turnAllowed(incoming,outgoing){
    const rules=incoming.b.rules?.get(incoming.road.wayId);
    if(!rules)return true;
    let only=false,permitted=false;
    for(const {to,rule} of rules){
      const matches=to===outgoing.road.wayId&&(!rule.endsWith('_u_turn')||outgoing.b===incoming.a);
      if(rule.startsWith('only_')){only=true;if(matches)permitted=true;}
      else if(matches)return false;
    }
    return !only||permitted;
  }
  destinationAt(x,z,tolerance){
    let best=null,bestDistance=tolerance;
    // Both directions of a two-way street share an OSM centerline. Resolve the
    // pin against its actual painted lane, including a shifted or tapering fork.
    for(const e of this.nearby(x,z,Math.ceil((tolerance+24)/120))){
      if(!e.drivable||project(e,x,z).dist>bestDistance+roadWidth(e.road))continue;
      const cuts=e.forward?e.segment.cuts:e.segment.cuts.map(t=>1-t).reverse();
      for(const lane of allowedLanes(e)){
        const offset=laneOffset(e,lane);
        let a=pointAt(e,cuts[0],offset);
        for(let j=1;j<cuts.length;j++){
          const b=pointAt(e,cuts[j],offset),dx=b[0]-a[0],dz=b[1]-a[1],length2=dx*dx+dz*dz;
          const fraction=length2?Math.max(0,Math.min(1,((x-a[0])*dx+(z-a[1])*dz)/length2)):0;
          const t=cuts[j-1]+fraction*(cuts[j]-cuts[j-1]),[px,pz]=pointAt(e,t,offset),distance=Math.hypot(px-x,pz-z);
          if(distance<bestDistance&&laneFits(e,t,lane,1.9)){bestDistance=distance;best={edge:e,t,x:px,z:pz};}
          a=b;
        }
      }
    }
    if(!best)return null;
    const {edge,t}=best;
    return {id:'map-'+edge.a.id+'-'+edge.b.id+'-'+Math.round(t*1000),label:edge.road.name||'Marked destination',
      point:[best.x,best.z],target:best};
  }
}
