import {prepareRouteGeometry} from './route-geometry.js';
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
const angle=(a,b)=>Math.atan2(a.uz*b.ux-a.ux*b.uz,a.ux*b.ux+a.uz*b.uz);
export const streetName=e=>e.road.name||e.road.ref||(/_link$/.test(e.road.kind)?'Connecting ramp':'Unnamed road');
export const shortStreet=name=>name.replace(/\b(Northwest|Northeast|Southwest|Southeast|North|South|East|West)\b/g,w=>({Northwest:'NW',Northeast:'NE',Southwest:'SW',Southeast:'SE',North:'N',South:'S',East:'E',West:'W'}[w]));
export function compassHeading(yaw){
  return ['S','SE','E','NE','N','NW','W','SW'][(Math.round(yaw/(Math.PI/4))%8+8)%8];
}

function junctionSeconds(incoming,outgoing){
  const n=incoming.b;
  if(!n.isJunction)return 0;
  const turn=angle(incoming,outgoing);
  return (n.signal?7:n.stop?3:0)+(Math.abs(turn)<.50?0:turn>0?5:2);
}
// The state includes the incoming edge because the legal exits depend on how
// the vehicle entered an intersection. Costs are seconds, including the final
// partial edge. Penalizing shared pavement is used only to discover alternatives.
function path(net,start,goal,penalties){
  if(start.edge===goal.edge&&start.t<=goal.t)return [start.edge];
  const heap=new Heap(),scores=new Map([[start.edge,0]]),previous=new Map();
  heap.push([0,start.edge,0]);
  const finish=edge=>{
    const result=[goal.edge];
    for(let e=edge;e;e=previous.get(e))result.push(e);
    return result.reverse();
  };
  let lastEdge=null,arrivalCost=Infinity;
  while(heap.a.length){
    const [estimate,edge,score]=heap.pop();
    if(estimate>=arrivalCost)break;
    if(scores.get(edge)!==score)continue;
    if(edge.b===goal.edge.a&&net.turnAllowed(edge,goal.edge)&&
      (goal.edge.b!==edge.a||!edge.b.out.some(o=>o.b!==edge.a&&o.drivable&&net.turnAllowed(edge,o)))){
      const cost=score+junctionSeconds(edge,goal.edge);
      if(cost<arrivalCost){lastEdge=edge;arrivalCost=cost;}
    }
    const exits=edge.b.out;
    for(const next of exits){
      if(!next.drivable||!net.turnAllowed(edge,next))continue;
      if(next.b===edge.a&&exits.some(o=>o.b!==edge.a&&o.drivable&&net.turnAllowed(edge,o)))continue;
      const cost=score+junctionSeconds(edge,next)+next.seconds*(next.road.kind==='service'?2.6:1)*(penalties?.get(next.segment)??1);
      if(cost>=(scores.get(next)??Infinity))continue;
      scores.set(next,cost);previous.set(next,edge);
      heap.push([cost+Math.hypot(next.b.x-goal.edge.a.x,next.b.z-goal.edge.a.z)/40,next,cost]);
    }
  }
  return lastEdge?finish(lastEdge):null;
}
export function itinerary(edges,startT,endT){
  const lengths=[],times=[];
  let meters=0,seconds=0;
  for(let i=edges.length-1;i>=0;i--){
    const edge=edges[i],fraction=i===edges.length-1?endT:1;
    meters+=edge.length*fraction;seconds+=edge.seconds*fraction+(i+1<edges.length?junctionSeconds(edge,edges[i+1]):0);
    lengths[i]=meters;times[i]=seconds;
  }
  return {edges,startT,endT,lengths,times,meters:Math.max(0,meters-edges[0].length*startT),
    seconds:Math.max(0,seconds-edges[0].seconds*startT)};
}
function portions(route){
  return route.edges.map((edge,i)=>edge.length*Math.max(0,(i===route.edges.length-1?route.endT:1)-(i===0?route.startT:0)));
}
function overlaps(a,b){
  const used=new Set(a.edges.map(e=>e.segment)),parts=portions(b);
  const shared=b.edges.reduce((m,e,i)=>m+(used.has(e.segment)?parts[i]:0),0);
  return shared/Math.max(1,Math.min(a.meters,b.meters))>.87;
}
// Overlap penalties can make a pair of ramps look faster than staying on the
// freeway. Retain the legal mainline when it really connects those endpoints.
function removeRampDetours(net,edges){
  const result=[];
  let exit=-1,distance=0;
  for(const edge of edges){
    const prev=result.at(-1);
    if(prev?.road.kind==='motorway'&&edge.road.kind==='motorway_link'){
      exit=result.length-1;distance=0;
    }
    if(exit>=0&&edge.road.kind==='motorway'){
      const from=result[exit],id=from.road.ref||from.road.name;
      if(id&&id===(edge.road.ref||edge.road.name)&&distance<=2500){
        const direct=path(net,{edge:from,t:1},{edge,t:0});
        if(direct?.every(e=>e.road.kind==='motorway'&&(e.road.ref||e.road.name)===id)){
          result.splice(exit+1,result.length-exit-1,...direct.slice(1,-1));
        }
      }
      exit=-1;
    }
    result.push(edge);
    distance+=edge.length;
  }
  return result;
}
export function routeChoices(net,start,goal,keep){
  const initial=path(net,start,goal);
  if(!initial)return [];
  const best=itinerary(initial,start.t,goal.t),choices=keep?[keep]:[best],weights=new Map();
  let last=best;
  if(keep&&!overlaps(keep,best))choices.push(best);
  if(best.meters>110){
    for(let i=0;i<5&&choices.length<3;i++){
      // Try an alternative approach to a shared trunk before penalizing the
      // whole corridor. Otherwise the first alternate often misses a good exit.
      const trunk=i===0?last.edges.findIndex(e=>e.road.kind==='motorway'):-1;
      const portion=trunk>0?last.edges.slice(0,trunk):last.edges;
      for(const e of portion){
        const penalty=i===1&&e.road.kind==='motorway'?1.6:.72;
        weights.set(e.segment,(weights.get(e.segment)??1)+penalty);
      }
      const edges=path(net,start,goal,weights);if(!edges)break;
      last=itinerary(removeRampDetours(net,edges),start.t,goal.t);
      if(last.seconds<=best.seconds*1.65+55&&choices.every(r=>!overlaps(r,last)))choices.push(last);
    }
  }
  const common=new Map();
  for(const r of choices)for(const name of new Set(r.edges.map(streetName)))common.set(name,(common.get(name)||0)+1);
  for(const r of choices){
    prepareRouteGeometry(r,start,goal);
    const roads=new Map(),parts=portions(r);
    r.edges.forEach((e,i)=>{const name=streetName(e);roads.set(name,(roads.get(name)||0)+parts[i]);});
    const score=([name,length])=>length/(common.get(name)**2);
    const ranked=[...roads].sort((a,b)=>score(b)-score(a));
    const distinctive=ranked.find(([name,length])=>common.get(name)===1&&length>=Math.min(200,r.meters*.1)
      &&name!=='Connecting ramp'&&name!=='Unnamed road');
    r.via=shortStreet((distinctive||ranked[0])[0]);
  }
  return choices;
}

export function nextManeuver(sim){
  if(!sim.reachable||sim.arrived||sim.offRouteSince!=null)return null;
  const r=sim.route,start=sim.routeIndex;
  let distance=(1-sim.ego.t)*r[start].length;
  for(let i=start+1;i<r.length;i++){
    const prev=r[i-1],edge=r[i],turn=angle(prev,edge),same=streetName(prev)===streetName(edge);
    if(prev.b.isJunction){
      const ramp=/_link$/.test(edge.road.kind)&&!/_link$/.test(prev.road.kind);
      const fork=prev.b.out.some(o=>o!==edge&&o.b!==prev.a&&o.drivable&&Math.abs(angle(prev,o))<.68);
      let side=null;
      if(Math.abs(turn)>2.65)side='uturn';
      else if(ramp)side='exit';
      else if(Math.abs(turn)>.48&&(!same||fork||Math.abs(turn)>1.05))side=turn>0?'left':'right';
      else if(fork&&!same&&Math.abs(turn)>.12)side=turn>0?'keep-left':'keep-right';
      if(side)return {distance,side,street:shortStreet(streetName(edge)),indicator:Math.abs(turn)<.04?'off':turn>0?'left':'right'};
    }
    distance+=edge.length;
  }
  return {distance:sim.remaining(),side:'arrive',street:sim.destination.label};
}
