import {clamp, pointAt, project, roadWidth} from './road-utils.js';
import {signalState} from './network.js';

const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const key=(x,z)=>Math.floor(x/100)+','+Math.floor(z/100);
function segmentIntersects(a,b,edge){
  const dx=b[0]-a[0],dz=b[1]-a[1],det=dx*edge.dz-dz*edge.dx;
  if(Math.abs(det)<.0001)return false;
  const x=edge.a.x-a[0],z=edge.a.z-a[1];
  const t=(x*edge.dz-z*edge.dx)/det,u=(x*dz-z*dx)/det;
  return t>.001&&t<.999&&u>=0&&u<=1;
}
function lengthOf(points){
  let sum=0;return points.map((p,i)=>{if(i)sum+=distance(p,points[i-1]);return sum;});
}
// Follow the center of the painted band, preserving any refuge or sidewalk
// approach between stripes on a crossing with several carriageways.
function paintedPath(points,marks){
  const lengths=lengthOf(points);
  const along=p=>{
    let best=Infinity,at=0;
    for(let i=1;i<points.length;i++){
      const a=points[i-1],b=points[i],dx=b[0]-a[0],dz=b[1]-a[1];
      const t=clamp(((p[0]-a[0])*dx+(p[1]-a[1])*dz)/(dx*dx+dz*dz||1),0,1);
      const d=Math.hypot(a[0]+t*dx-p[0],a[1]+t*dz-p[1]);
      if(d<best){best=d;at=lengths[i-1]+t*(lengths[i]-lengths[i-1]);}
    }
    return at;
  };
  const spans=marks.map(m=>{
    const a=along(m.a),b=along(m.b);
    return a<b?{lo:a,hi:b,entry:m.a,exit:m.b}:{lo:b,hi:a,entry:m.b,exit:m.a};
  }).sort((a,b)=>a.lo-b.lo);
  const route=[points[0]];let i=1;
  for(const s of spans){
    while(i<points.length-1&&lengths[i]<s.lo)route.push(points[i++]);
    route.push(s.entry,s.exit);
    while(i<points.length-1&&lengths[i]<=s.hi)i++;
  }
  route.push(...points.slice(i));
  return route.filter((p,k)=>!k||distance(p,route[k-1])>.015);
}
function direction(link,end){
  const p=link.points,n=p.length;
  const [a,b]=end?[p[n-2],p[n-1]]:[p[0],p[1]];
  return Math.atan2(b[0]-a[0],b[1]-a[1]);
}

// A sidewalk and a crossing only connect at a shared mapped pedestrian node.
// Vehicle centerline connectivity (including one-way direction) has no say here.
export class WalkingNetwork{
  constructor(data,asset,net){
    this.grid=new Map();this.markings=[];this.pavement=[];
    this.net=net;
    const nodes=new Map(),byRoadNode=new Map();
    const getNode=(id,layer,p)=>{
      const k=layer+':'+id;
      if(!nodes.has(k))nodes.set(k,{p:[...p],out:[],curb:false});
      return nodes.get(k);
    };
    for(const c of asset.crossings){
      const road=data.roads[c.roadIndex],node=net.nodes.get(c.nodeId);
      const edges=node?.in.filter(e=>e.road===road || (e.road.layer===c.layer && e.road.name===road?.name));
      if(!edges?.length||!road||road.tunnel)continue;
      const e=edges.find(e=>e.road===road)||edges[0];
      let dx=c.ends?c.ends[1][0]-c.ends[0][0]:-e.uz;
      let dz=c.ends?c.ends[1][1]-c.ends[0][1]:e.ux;
      const norm=Math.hypot(dx,dz);if(norm<.01)continue;dx/=norm;dz/=norm;
      const sine=Math.abs(dx*e.uz-dz*e.ux);
      if(sine<.4)continue;
      const half=(roadWidth(road)/2-.23)/sine;
      const [x,z]=c.p;
      const m={p:c.p,a:[x-dx*half,z-dz*half],b:[x+dx*half,z+dz*half],road,edge:e,signalized:c.signalized,waiting:0,occupied:0};
      // Use the same phase for a mapped crossing and the adjacent intersection.
      if(m.signalized&&!node.signal){
        let nearest=null,dist=40;
        for(const n of net.controlled){
          const d=Math.hypot(n.x-x,n.z-z);
          if(d<dist && n.in.some(a=>a.road.layer===c.layer&&a.road.name===road.name)){dist=d;nearest=n;}
        }
        node.signal=true;node.phase=nearest?.phase??Math.abs(Math.round(x/95)+Math.round(z/95))%7;
      }
      for(const approach of edges)(approach.crosswalks??=[]).push(m);
      node.crossing=true;
      this.markings.push(m);
      const marks=byRoadNode.get(c.nodeId)||[];marks.push(m);byRoadNode.set(c.nodeId,marks);
    }
    // A generalized road surface can be wider than its OSM centerline implies.
    // Bring mapped sidewalk vertices inside that surface out to its modeled curb.
    const surfaceCache=new Map();
    const nearby=(p)=>{
      const gx=Math.floor(p[0]/120),gz=Math.floor(p[1]/120),k=gx+','+gz;
      if(!surfaceCache.has(k))surfaceCache.set(k,net.nearby(p[0],p[1],1).filter(e=>e.road.oneway||e.a.id<e.b.id));
      return surfaceCache.get(k);
    };
    const nearestRoad=(p,layer)=>{
      let hit=null,best=22;
      for(const e of nearby(p)){
        if(e.road.layer!==layer||e.road.tunnel)continue;
        const h=project(e,...p);if(h.dist>=best)continue;
        best=h.dist;hit={e,...h};
      }
      return hit;
    };
    for(const way of asset.sidewalks){
      const vertices=way.ids.map((id,i)=>{
        const n=getNode(id,way.layer,way.p[i]);if(n.prepared)return n;
        n.prepared=true;
        const hit=nearestRoad(n.p,way.layer);
        n.road=hit?.e.road;
        if(!hit)return n;
        const curb=roadWidth(n.road)/2+.85;
        if(hit.dist<curb && hit.dist>.25){
          const cp=pointAt(hit.e,hit.t);
          n.p=[cp[0]+(n.p[0]-cp[0])*curb/hit.dist,cp[1]+(n.p[1]-cp[1])*curb/hit.dist];
        }
        return n;
      });
      for(let i=1;i<vertices.length;i++){
        const a=vertices[i-1],b=vertices[i];if(distance(a.p,b.p)<.12)continue;
        const mid=[(a.p[0]+b.p[0])/2,(a.p[1]+b.p[1])/2];
        if(nearby(mid).some(e=>e.road.layer===way.layer && e.road.kind!=='service' && segmentIntersects(a.p,b.p,e)))continue;
        const road=nearestRoad(mid,way.layer)?.e.road;
        const pair=this.add(a,b,[a.p,b.p],road,[]);
        a.curb=b.curb=true;
        this.pavement.push({a:a.p,b:b.p,road});
        const cells=new Set();
        const steps=Math.max(1,Math.ceil(pair.length/65));
        for(let j=0;j<=steps;j++){
          const t=j/steps,k=key(a.p[0]+(b.p[0]-a.p[0])*t,a.p[1]+(b.p[1]-a.p[1])*t);
          if(cells.has(k))continue;cells.add(k);
          if(!this.grid.has(k))this.grid.set(k,[]);this.grid.get(k).push(pair);
        }
      }
    }
    const fragments=new Map();
    const append=(a,b,points,marks)=>{
      if(!fragments.has(a))fragments.set(a,[]);
      fragments.get(a).push({a,b,points,marks});
    };
    for(const path of asset.paths){
      const marks=[...new Set(path.ids.flatMap(id=>(byRoadNode.get(id)||[]).filter(m=>m.road.layer===path.layer)))];
      const a=getNode(path.ids[0],path.layer,path.p[0]),b=getNode(path.ids.at(-1),path.layer,path.p.at(-1));
      if(a===b)continue;
      const points=[a.p,...path.p.slice(1,-1),b.p];
      append(a,b,points,marks);append(b,a,[...points].reverse(),marks);
    }
    // Some crossings are split across two carriageways. Traverse those fragments
    // as a single curb-to-curb trip; never turn around at a road centerline.
    for(const [start,legs] of fragments){
      if(!start.curb)continue;
      for(const first of legs){
        let leg=first;
        const visited=new Set([start]),points=[...leg.points],marks=[...leg.marks];
        while(!leg.b.curb&&!visited.has(leg.b)&&visited.size<10){
          visited.add(leg.b);
          const next=(fragments.get(leg.b)||[]).filter(l=>!visited.has(l.b));
          if(next.length!==1)break;
          leg=next[0];points.push(...leg.points.slice(1));marks.push(...leg.marks);
        }
        if(!leg.b.curb||leg.b===start||!marks.length||start.out.some(l=>l.b===leg.b&&l.marks.length))continue;
        const unique=[...new Set(marks)];
        this.add(start,leg.b,paintedPath(points,unique),unique[0].road,unique);
      }
    }
  }
  add(a,b,points,road,marks){
    const make=(a,b,points)=>{
      const cumulative=lengthOf(points);
      const link={a,b,road,points,marks,cumulative,length:cumulative.at(-1)};
      a.out.push(link);return link;
    };
    const first=make(a,b,points),reverse=make(b,a,[...points].reverse());
    first.reverse=reverse;reverse.reverse=first;return first;
  }
  nearby(x,z){
    const found=new Set(),gx=Math.floor(x/100),gz=Math.floor(z/100);
    for(let i=gx-2;i<=gx+2;i++)for(let j=gz-2;j<=gz+2;j++)for(const link of this.grid.get(i+','+j)||[])found.add(link);
    return [...found];
  }
  next(link,sim,turn){
    const onward=link.b.out.filter(l=>l!==link.reverse && !(link.marks.length&&l.marks.length));
    if(!onward.length)return link.reverse;
    const heading=direction(link,true),preferred=heading+(turn==='left'?Math.PI/2:turn==='right'?-Math.PI/2:0);
    return onward.map(l=>({l,score:sim.random()*2.3+Math.cos(direction(l,false)-preferred)})).sort((a,b)=>b.score-a.score)[0].l;
  }
  place(a,city){
    const link=a.walk,s=clamp(a.progress,0,link.length);
    let i=1;
    while(i<link.points.length-1&&link.cumulative[i]<s)i++;
    const p=link.points[i-1],q=link.points[i];
    const t=clamp((s-link.cumulative[i-1])/Math.max(.001,link.cumulative[i]-link.cumulative[i-1]),0,1);
    a.x=p[0]+(q[0]-p[0])*t;a.z=p[1]+(q[1]-p[1])*t;a.yaw=Math.atan2(q[0]-p[0],q[1]-p[1]);
    const y=link.road?city.roadElevation(link.road,a.x,a.z):city.elevation(a.x,a.z);
    a.y=y+(link.marks.length ? .02 : .13);
  }
  canEnter(link,sim){
    for(const m of link.marks){
      if(m.signalized && signalState(m.edge,sim.elapsed)!=='red')return false;
      for(const other of sim.neighbors(...m.p)){
        if(other.kind==='pedestrian'||Math.abs(other.y-sim.city.roadElevation(m.road,...m.p))>2.6)continue;
        const ux=Math.sin(other.yaw),uz=Math.cos(other.yaw),dx=m.p[0]-other.x,dz=m.p[1]-other.z;
        const along=dx*ux+dz*uz,across=Math.abs(dx*uz-dz*ux);
        if(across>roadWidth(m.road)/2 || along< -3)continue;
        if(along<3.2 || (other.speed>.6 && along<other.speed*2.4+3.3))return false;
      }
    }
    return true;
  }
  advance(a,dt,sim){
    const desired=a.desired*(a.intent?.pace??1);
    if(a.waiting){
      if(!this.canEnter(a.walk,sim)){a.speed=0;return;}
      a.waiting=false;
    }
    a.speed=desired;a.progress+=a.speed*dt;
    if(a.progress>=a.walk.length){
      const next=this.next(a.walk,sim,a.intent?.turn);
      a.progress=0;a.walk=next;a.waiting=next.marks.length>0;
      if(a.waiting)a.speed=0;
    }
    this.place(a,sim.city);
  }
}
