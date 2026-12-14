// A mapped stop line, median junction and exit crosswalk can be separate road
// nodes at one intersection. Only traffic entering its boundary gets a light.
import {laneCount, laneOffset, pointAt, roadLayout} from './road-profile.js';

const GREEN=24, YELLOW=3.5, CLEAR=1.5, SLOT=GREEN+YELLOW+CLEAR;
const WALK=7;
const roadName=r=>(r.name||r.ref||'').replace(/^(northwest|northeast|southwest|southeast|north|south|west|east) /i,'');
const dot=(a,b)=>a.ux*b.ux+a.uz*b.uz;
function streetNames(n){
  return new Set([...n.in,...n.out].map(e=>roadName(e.road)).filter(Boolean));
}
function streetJunction(n){
  if(!n.isJunction)return false;
  const arms=new Set();
  for(const e of [...n.in,...n.out])if(e.road.kind!=='service')arms.add(e.a===n?e.b:e.a);
  return arms.size>=3;
}
// Follow actual connected roads, which keeps overpasses and parallel streets apart.
function trace(start,limit,accept){
  const queue=[{node:start,d:0,path:[start]}],visited=new Set();
  while(queue.length){
    queue.sort((a,b)=>b.d-a.d);
    const {node,d,path}=queue.pop();
    if(visited.has(node))continue;
    visited.add(node);
    if(accept(node))return path;
    if(node!==start&&streetJunction(node))continue;
    for(const e of [...node.in,...node.out]){
      const next=e.a===node?e.b:e.a;
      if(d+e.length<=limit&&!visited.has(next))queue.push({node:next,d:d+e.length,path:[...path,next]});
    }
  }
  return null;
}
function stageFor(axes,edge){
  return axes.reduce((best,axis,i)=>Math.abs(dot(edge,axis))>Math.abs(dot(edge,axes[best]))?i:best,0);
}
// Parallel headings can belong to separate approaches that converge at the
// same node. Releasing both queues together can trap their noses upstream of
// the node, even when their final lane numbers differ.
function converging(a,b){
  return a.b===b.b&&a.a!==b.a&&dot(a,b)>.5;
}
function entryStages(entries,axes){
  const stage=new Map(entries.map(e=>[e,stageFor(axes,e)]));
  const assigned=[];
  for(const e of [...entries].sort((a,b)=>Number(a.road.kind.endsWith('_link'))-Number(b.road.kind.endsWith('_link')))){
    if(assigned.some(other=>stage.get(other)===stage.get(e)&&converging(other,e))){
      stage.set(e,axes.length);axes.push(e);
    }
    assigned.push(e);
  }
  return stage;
}
function makeLine(entry,setback,group,stage){
  let edge=entry;
  const approach=[entry];
  // Keep the bar in front of the crossing even when OSM splits the approach
  // into pieces shorter than the setback.
  while(setback>edge.length){
    const prev=edge.a.in.filter(e=>e.a!==edge.b&&dot(e,edge)>.82&&!group.has(e.a));
    if(edge.a.isJunction||prev.length!==1)break;
    setback-=edge.length;edge=prev[0];approach.push(edge);
  }
  const t=Math.max(0,1-setback/edge.length);
  const line={edge,t,stage,entry};
  edge.light=line;
  for(const piece of approach)piece.signalApproach=line;
  (edge.segment.stopBars??=[]).push(line);
  return line;
}
export function installSignals(net,marks){
  const seeds=new Set(net.controlled),groups=new Map(),anchors=new Set();
  for(const m of marks)if(m.signalized)seeds.add(m.edge.b);
  function join(path){
    const existing=new Set(path.map(n=>groups.get(n)).filter(Boolean));
    const group=existing.values().next().value||new Set();
    for(const other of existing)if(other!==group)for(const n of other){group.add(n);groups.set(n,group);}
    for(const n of path){group.add(n);groups.set(n,group);}
  }
  for(const n of seeds){
    const path=trace(n,28,streetJunction);
    if(path){join(path);anchors.add(path.at(-1));}
    else join([n]);
  }
  // Two one-way halves of a divided street have separate junctions on the
  // cross street. Join the halves when the same two streets meet at both.
  for(const a of anchors){
    const names=streetNames(a);
    const path=trace(a,26,n=>n!==a&&streetJunction(n)&&
      [...streetNames(n)].filter(s=>names.has(s)).length>=2);
    if(path)join(path);
  }
  for(const n of seeds)if(!streetJunction(n)){
    const path=trace(n,14,p=>p!==n&&seeds.has(p)&&groups.get(p)!==groups.get(n));
    if(path)join(path);
  }
  // Bring the paint on the near and far side into the same controlled area.
  for(const m of marks){
    const n=m.edge.b;
    if(groups.has(n))continue;
    const path=trace(n,16,p=>anchors.has(p));
    if(path)join(path);
  }
  for(const group of new Set(groups.values())){
    const entries=[...group].flatMap(n=>n.in.filter(e=>!group.has(e.a)&&laneCount(e)>0));
    if(!entries.length)continue;
    const axes=[];
    entries.sort((a,b)=>laneCount(b)-laneCount(a)||a.a.id-b.a.id);
    for(const e of entries)if(!axes.some(axis=>Math.abs(dot(e,axis))>.84))axes.push(e);
    const stages=entryStages(entries,axes);
    const first=entries[0].b;
    const control={offset:Math.abs(Math.round(first.x/6)+Math.round(first.z/7))%59,count:Math.max(2,axes.length),axes};
    for(const n of group){n.signal=true;n.controller=control;}
    for(const entry of entries){
      const stage=stages.get(entry);
      const trim=entry.segment.trim[entry.forward?1:0];
      let setback=entry.b.isJunction?Math.max(3,Math.min(22,trim)+.7):.8;
      // The leading corner of an angled zebra can reach upstream of its map node.
      for(const m of entry.crosswalks||[]){
        const along=p=>(p[0]-entry.b.x)*entry.ux+(p[1]-entry.b.z)*entry.uz;
        setback=Math.max(setback,2.6-Math.min(along(m.a),along(m.b)));
      }
      const line=makeLine(entry,setback,group,stage);
      line.control=control;
      // Place the head beyond the stopping driver. A divided intersection may
      // also include an island and a second set of stripes before the far curb.
      const reach=Math.max(0,...[...group].map(n=>(n.x-entry.b.x)*entry.ux+(n.z-entry.b.z)*entry.uz));
      const crossHalf=Math.max(0,...[...entry.b.in,...entry.b.out]
        .filter(e=>Math.abs(dot(e,entry))<.8).map(e=>roadLayout(e.road).half));
      const far=Math.max(17-setback,reach+3,crossHalf+2);
      const center=(laneOffset(entry,0)+laneOffset(entry,laneCount(entry)-1))/2;
      const mount=offset=>{
        const [x,z]=pointAt(entry,1,offset);
        return [x+entry.ux*far,z+entry.uz*far];
      };
      line.pole=mount(roadLayout(entry.road).half+.85);
      line.head=mount(center);
    }
  }
  for(const m of marks){
    const c=m.edge.b.controller;
    if(c){
      const line=m.edge.signalApproach;
      m.signalized=true;m.control=c;m.stage=line?.control===c?line.stage:stageFor(c.axes,m.edge);
    }
  }
}
function clock(control,time){
  return (time+control.offset)%(SLOT*control.count);
}
export function clearanceEnds(line,time){
  return time+SLOT-clock(line.control,time)%SLOT;
}
export function signalState(edge,time){
  const line=edge.light;
  if(!line)return 'green';
  const t=clock(line.control,time);
  if(Math.floor(t/SLOT)!==line.stage)return 'red';
  const age=t%SLOT;
  return age<GREEN?'green':age<GREEN+YELLOW?'amber':'red';
}
export function pedestrianSignal(mark,time){
  if(!mark.control)return 'walk';
  const t=clock(mark.control,time);
  if(Math.floor(t/SLOT)!==(mark.stage+1)%mark.control.count)return 'stop';
  const age=t%SLOT;
  return age<WALK?'walk':age<GREEN+YELLOW?'clear':'stop';
}
