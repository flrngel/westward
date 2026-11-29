import {allowedLanes,junctionHull,laneFits,laneOffset,roadPavement,pointAt} from './road-profile.js';

const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const mix=(a,b,t)=>[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t];
const center=(edge,t,lane)=>pointAt(edge,t,laneOffset(edge,lane));
const flat=()=>0;
const smooth=v=>v*v*(3-2*v);

function candidates(edge,t){
  const legal=allowedLanes(edge),fit=legal.filter(lane=>laneFits(edge,t,lane,1.9));
  return fit.length?fit:legal;
}

// Minimize gaps between connected lane ends. A lane change needs a contiguous
// set of permitted lanes and enough road length before the next junction.
function lanePlan(choice,start,goal){
  const edges=choice.edges,history=[];
  let previous=[];
  for(const [i,edge] of edges.entries()){
    const lo=i===0?choice.startT:0,hi=i===edges.length-1?choice.endT:1;
    const length=(hi-lo)*edge.length;
    const atDestination=i===edges.length-1&&Number.isFinite(goal?.x)&&Number.isFinite(goal?.z);
    const atOrigin=i===0&&Number.isFinite(start?.x)&&Number.isFinite(start?.z);
    const nearest=(lanes,t,point)=>lanes.reduce((a,b)=>distance(center(edge,t,a),point)<=distance(center(edge,t,b),point)?a:b);
    let enter=candidates(edge,lo),exit=candidates(edge,hi);
    if(atOrigin)enter=[nearest(enter,lo,[start.x,start.z])];
    if(atDestination)exit=[nearest(exit,hi,[goal.x,goal.z])];
    const states=[];
    for(const to of exit){
      let best;
      for(const from of enter){
        const count=Math.abs(to-from),legal=allowedLanes(edge);
        if(count&&(length<18*count||legal.filter(l=>l>=Math.min(from,to)&&l<=Math.max(from,to)).length!==count+1))continue;
        const pos=center(edge,lo,from);
        let cost=Infinity,prev=null;
        if(!previous.length)cost=0;
        else for(const state of previous){
          const gap=distance(state.end,pos);
          const nextCost=state.cost+gap*gap;
          if(nextCost<cost){prev=state;cost=nextCost;}
        }
        const end=center(edge,hi,to);
        cost+=count*2.5;
        if(!best||cost<best.cost)best={lo,hi,from,to,cost,end,prev};
      }
      if(best)states.push(best);
    }
    // Some geometry fragments are smaller than a car. Choose the closest
    // available lane across the taper even if a complete merge cannot fit.
    if(!states.length){
      const from=enter[0],to=exit.reduce((a,b)=>Math.abs(a-from)<Math.abs(b-from)?a:b);
      const pos=center(edge,lo,from);
      const cost=p=>p.cost+distance(p.end,pos)**2;
      const prev=previous.length?previous.reduce((a,b)=>cost(a)<cost(b)?a:b):null;
      states.push({lo,hi,from,to,cost:prev?cost(prev):0,end:center(edge,hi,to),prev});
    }
    previous=states;
  }
  let state=previous.reduce((a,b)=>a.cost<=b.cost?a:b);
  while(state){history.push({lo:state.lo,hi:state.hi,from:state.from,to:state.to});state=state.prev;}
  return history.reverse();
}
function lanePoint(edge,part,t){
  if(part.from===part.to)return center(edge,t,part.to);
  const u=clamp((t-part.lo)/Math.max(.0001,part.hi-part.lo),0,1);
  const fraction=smooth(u);
  return pointAt(edge,t,(1-fraction)*laneOffset(edge,part.from)+fraction*laneOffset(edge,part.to));
}
function curve(c,u){
  const q=mix(c.a,c.b,u),r=mix(c.b,c.c,u),s=mix(c.c,c.d,u);
  return mix(mix(q,r,u),mix(r,s,u),u);
}
function corridorPolygons(e,f){
  const polygons=[];
  for(const edge of [e,f]){
    const mesh=roadPavement(edge.road,edge.segment,flat);
    for(const rows of mesh.tiles)for(let i=1;i<rows.length;i++){
      const [a,b]=rows[i-1],[d,c]=rows[i];
      for(const triangle of [[a,b,c],[a,c,d]])polygons.push(triangle.map(([x,,z])=>[x,z]));
    }
    for(const j of edge.segment.junctions||[])if(j)polygons.push(junctionHull(j));
  }
  return polygons;
}
// A chord is on the paved corridor if its clipped intervals in the source
// triangles cover the whole segment. Endpoint-only tests miss narrow gaps.
function supportedChord(polygons,a,b){
  const spans=[];
  for(const ring of polygons){
    if(ring.length<3)continue;
    const [p,q,r]=ring;
    const sign=Math.sign((q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0]));
    if(!sign)continue;
    let lo=0,hi=1;
    for(let i=0;i<ring.length;i++){
      const p=ring[i],q=ring[(i+1)%ring.length],dx=q[0]-p[0],dz=q[1]-p[1];
      const side=v=>sign*(dx*(v[1]-p[1])-dz*(v[0]-p[0]))+1e-7;
      const start=side(a),end=side(b);
      if(start<0&&end<0){hi=-1;break;}
      if(start<0)lo=Math.max(lo,start/(start-end));
      if(end<0)hi=Math.min(hi,start/(start-end));
    }
    if(hi>=lo){
      if(lo<=1e-8&&hi>=1-1e-8)return true;
      spans.push([lo,hi]);
    }
  }
  spans.sort((a,b)=>a[0]-b[0]);
  let end=0;
  for(const [lo,hi] of spans){
    if(lo>end+1e-7)return false;
    end=Math.max(hi,end);if(end>=1-1e-7)return true;
  }
  return false;
}
function linkPoint(link,u){
  const i=Math.max(1,link.knots.findIndex(k=>k.u>=u-1e-10));
  const a=link.knots[i-1],b=link.knots[i];
  return mix(a.p,b.p,clamp((u-a.u)/(b.u-a.u),0,1));
}
function joinParts(edges,parts,i){
  const e=edges[i],f=edges[i+1],left=parts[i],right=parts[i+1];
  const b=lanePoint(e,left,1),c=lanePoint(f,right,0),gap=distance(b,c);
  const cosine=e.ux*f.ux+e.uz*f.uz;
  if(gap<.002&&cosine>.99)return;
  const reach=Math.min(10,Math.max(3,gap*1.35+2,8*(1-cosine)));
  const before=Math.min(reach,(1-left.lo)*e.length*.47),after=Math.min(reach,right.hi*f.length*.47);
  if(before+after<.0001)return;
  const a=lanePoint(e,left,1-before/e.length),d=lanePoint(f,right,after/f.length);
  const link={a,b,c,d,before,after};
  const polygons=corridorPolygons(e,f),node=[e.b.x,e.b.z],middle=before/(before+after);
  const count=Math.max(6,Math.ceil((before+after)/1.5));
  const fractions=[...new Set([...Array.from({length:count+1},(_,j)=>j/count),middle])].sort((a,b)=>a-b);
  const covered=knots=>knots.every((k,j)=>!j||supportedChord(polygons,knots[j-1].p,k.p));
  link.knots=fractions.map(u=>({u,p:curve(link,u)}));
  if(!covered(link.knots)){
    const tighter={a,b:node,c:node,d};
    link.knots=fractions.map(u=>({u,p:curve(tighter,u)}));
    if(!covered(link.knots))link.knots=[{u:0,p:a},{u:clamp(middle,1e-5,1-1e-5),p:node},{u:1,p:d}];
  }
  left.out=link;right.in=link;
}
export function prepareRouteGeometry(choice,start,goal){
  const parts=lanePlan(choice,start,goal);
  choice.geometry=parts;
  for(let i=0;i<parts.length-1;i++)joinParts(choice.edges,parts,i);
  parts.forEach((p,i)=>{
    const e=choice.edges[i],cuts=[p.lo,p.hi,...e.segment.cuts.map(t=>e.forward?t:1-t)];
    if(p.from!==p.to)for(let j=1;j<8;j++)cuts.push(p.lo+(p.hi-p.lo)*j/8);
    for(const k of p.in?.knots||[]){
      const from=k.u*(p.in.before+p.in.after)-p.in.before;
      if(from>=0)cuts.push(from/e.length);
    }
    for(const k of p.out?.knots||[]){
      const to=p.out.before-k.u*(p.out.before+p.out.after);
      if(to>=0)cuts.push(1-to/e.length);
    }
    p.stations=[...new Set(cuts.filter(t=>t>=p.lo&&t<=p.hi))].sort((a,b)=>a-b);
  });
  return choice;
}
export function routeStations(choice,i){return choice.geometry[i].stations;}
export function routePoint(choice,i,t){
  const e=choice.edges[i],p=choice.geometry[i];
  t=clamp(t,p.lo,p.hi);
  const from=t*e.length,to=(1-t)*e.length;
  const link=p.in&&from<=p.in.after?p.in:p.out&&to<=p.out.before?p.out:null;
  if(!link)return lanePoint(e,p,t);
  const at=link===p.in?link.before+from:link.before-to;
  return linkPoint(link,clamp(at/(link.before+link.after),0,1));
}
