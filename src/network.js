import { project, pointAt, laneOffset, speedLimit } from './road-utils.js';

class Heap {
  a=[];
  push(item) {
    let i=this.a.length;
    this.a.push(item);
    while(i) {
      const p=(i-1)>>1;
      if(this.a[p][0]<=item[0]) break;
      this.a[i]=this.a[p]; i=p;
    }
    this.a[i]=item;
  }
  pop(){
    const first=this.a[0], last=this.a.pop();
    if(this.a.length){
      let i=0;
      while(i*2+1<this.a.length){
        let c=i*2+1;
        if(c+1<this.a.length && this.a[c+1][0]<this.a[c][0]) c++;
        if(this.a[c][0]>=last[0]) break;
        this.a[i]=this.a[c]; i=c;
      }
      this.a[i]=last;
    }
    return first;
  }
}
const gridKey=(x,z)=>Math.floor(x/120)+','+Math.floor(z/120);

export class Network {
  constructor(data) {
    this.grid=new Map(); this.nodes=new Map(); this.edges=[]; this.controlled=[];
    const node=(id,p)=>{
      if(!this.nodes.has(id)) this.nodes.set(id,{id,x:p[0],z:p[1],out:[],in:[]});
      return this.nodes.get(id);
    };
    for(const road of data.roads) {
      if(!/^(motorway|trunk|primary|secondary|tertiary)(_link)?$|^(residential|unclassified|living_street|service|road)$/.test(road.kind)) continue;
      for(let i=1;i<road.p.length;i++){
        const a=node(road.ids[i-1],road.p[i-1]), b=node(road.ids[i],road.p[i]);
        const length=Math.hypot(a.x-b.x,a.z-b.z);
        if(length<0.15) continue;
        const add=(s,t)=>{
          const dx=t.x-s.x,dz=t.z-s.z;
          const e={a:s,b:t,forward:s===a,dx,dz,length,ux:dx/length,uz:dz/length,yaw:Math.atan2(dx,dz),road};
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
      n.signal=true; n.phase=Math.abs(Math.round(n.x/95)+Math.round(n.z/95))%7;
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
    const usable=e=>e.road.kind!=='service' && (!location.west || e.dx<0);
    const hit=this.nearest(x,z,e=>usable(e)&&location.street.test(e.road.name))||this.nearest(x,z,usable);
    const [px,pz]=pointAt(hit.e,hit.t,laneOffset(hit.e));
    return {x:px,z:pz,yaw:hit.e.yaw,edge:hit.e,t:hit.t};
  }
  route(start,goal) {
    const heap=new Heap(), scores=new Map([[start,0]]), previous=new Map();
    heap.push([0,start,0]);
    while(heap.a.length){
      const [,node,cost]=heap.pop();
      if(cost!==scores.get(node)) continue;
      if(node===goal){
        const edges=[];
        for(let n=goal;n!==start;) {const e=previous.get(n);edges.push(e);n=e.a;}
        return edges.reverse();
      }
      for(const e of node.out) {
        const next=cost+e.length/speedLimit(e.road)*(e.road.kind==='service'?2.5:1);
        if(next>=(scores.get(e.b)??Infinity)) continue;
        previous.set(e.b,e);scores.set(e.b,next);
        heap.push([next+Math.hypot(goal.x-e.b.x,goal.z-e.b.z)/90,e.b,next]);
      }
    }
    return [];
  }
}
export function signalState(edge,time){
  if(!edge.b.signal) return 'green';
  const cross=Math.abs(edge.dx)>Math.abs(edge.dz);
  const t=(time+edge.b.phase+(cross?19:0))%38;
  return t<15?'green':t<18?'amber':'red';
}
