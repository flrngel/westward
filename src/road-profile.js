// All lateral distances use metres, positive to the right of the mapped way.
// Lane indices count out from the median in the driver's direction of travel.
const clamp=(v,lo,hi)=>Math.min(hi,Math.max(lo,v));
const layouts=new WeakMap();
export function roadLayout(road){
  if(layouts.has(road))return layouts.get(road);
  const freeway=/motorway|trunk/.test(road.kind);
  const n=road.lanes||(freeway?3:road.kind==='service'?1:2);
  const left=road.oneway===1?0:road.oneway===-1?n:
    clamp(road.backwardLanes??(n-(road.forwardLanes??Math.ceil(n/2))),0,n);
  const pitch=freeway?3.65:3.2;
  const layout=section(left,n-left,pitch,road.leftBikeLane?2.25:.7,road.rightBikeLane?2.25:.7);
  const transit=(dir,count)=>road[dir+'BusMask']||(road[dir+'CurbBus']?1<<(count-1):0);
  layout.busLeft=left?transit('backward',left):0;
  layout.busRight=n-left?transit('forward',n-left):0;
  layouts.set(road,layout);
  return layout;
}
function section(left,right,pitch,shoulderL,shoulderR){
  const half=((left+right)*pitch+shoulderL+shoulderR)/2;
  const lo=-half+shoulderL,hi=half-shoulderR;
  return {left,right,pitch,shoulderL,shoulderR,half,lo,hi,median:lo+left*pitch};
}
function flip(s){
  return {...section(s.right,s.left,s.pitch,s.shoulderR,s.shoulderL),busLeft:s.busRight,busRight:s.busLeft};
}
const curbBus=(mask,count)=>count>0 && (mask & (1<<(count-1)))!==0;

export function prepareRoadProfiles(roads){
  const ends=new Map(),segments=[];
  const add=(id,end)=>{if(!ends.has(id))ends.set(id,[]);ends.get(id).push(end);};
  for(const r of roads){
    r.segments=[];
    for(let i=0;i<r.p.length-1;i++){
      const a=r.p[i],b=r.p[i+1],dx=b[0]-a[0],dz=b[1]-a[1],length=Math.hypot(dx,dz);
      if(length<.08){r.segments.push(null);continue;}
      const base=roadLayout(r),nx=-dz/length,nz=dx/length;
      const s={a,b,length,nx,nz,base,join:[],next:[],phase:null};
      r.segments.push(s);segments.push(s);
      add(r.ids[i],{s,end:0});add(r.ids[i+1],{s,end:1});
    }
  }
  for(const pair of ends.values()){
    if(pair.length!==2)continue; // Junction mouths remain open for turning traffic.
    const [{s:a,end:i},{s:b,end:j}]=pair,sign=i===j?-1:1;
    const dot=sign*(a.nx*b.nx+a.nz*b.nz);
    if(dot<-.55)continue;
    const nx=(a.nx+sign*b.nx)/(1+dot),nz=(a.nz+sign*b.nz)/(1+dot);
    const p=a.base,q=sign===1?b.base:flip(b.base);
    // Keep through lanes at full width. An extra outside lane tapers into the
    // curb line on the wider approach; both meshes share this exact cross section.
    const shared=section(Math.min(p.left,q.left),Math.min(p.right,q.right),(p.pitch+q.pitch)/2,
      (p.shoulderL+q.shoulderL)/2,(p.shoulderR+q.shoulderR)/2);
    if(shared.left+shared.right===0)continue;
    if(curbBus(p.busLeft,p.left)&&curbBus(q.busLeft,q.left))shared.busLeft=1<<(shared.left-1);
    if(curbBus(p.busRight,p.right)&&curbBus(q.busRight,q.right))shared.busRight=1<<(shared.right-1);
    a.join[i]={nx,nz,shape:shared}; b.join[j]={nx:nx*sign,nz:nz*sign,shape:sign===1?shared:flip(shared)};
    a.next[i]={s:b,end:j};b.next[j]={s:a,end:i};
  }
  function phase(s,entry){
    let distance=0;
    while(s&&s.phase===null){
      s.sign=entry===0?1:-1;s.phase=entry===0?distance:distance+s.length;
      distance+=s.length;
      const next=s.next[1-entry];s=next?.s;entry=next?.end;
    }
  }
  for(const s of segments)if(!s.next[0]||!s.next[1])phase(s,s.next[0]?1:0);
  for(const s of segments)if(s.phase===null)phase(s,0);
}
function atJoin(offset,base,shape){
  // Preserve kerbs and paint outside the shoulder when its width changes.
  if(offset<=-base.half)return -shape.half+(offset+base.half);
  if(offset>=base.half)return shape.half+(offset-base.half);
  if(offset<=base.lo)return shape.lo+(offset-base.lo)*shape.shoulderL/base.shoulderL;
  if(offset>=base.hi)return shape.hi+(offset-base.hi)*shape.shoulderR/base.shoulderR;
  const scale=shape.pitch/base.pitch;
  // A curbside transit lane continues through a general-purpose lane drop.
  const keepLeft=shape.busLeft?shape.pitch:0,keepRight=shape.busRight?shape.pitch:0;
  if(keepLeft && offset<base.lo+base.pitch)return shape.lo+(offset-base.lo)*scale;
  if(keepRight && offset>base.hi-base.pitch)return shape.hi+(offset-base.hi)*scale;
  return clamp(shape.median+(offset-base.median)*scale,shape.lo+keepLeft,shape.hi-keepRight);
}
export function sectionPoint(s,t,offset){
  const a=s.join[0],b=s.join[1],start=s.a,end=s.b;
  // Blend into the common end frame over at most 35 m on either side.
  const reach=Math.min(35,s.length*.5);
  const wa=a?Math.max(0,1-t*s.length/reach):0,wb=b?Math.max(0,1-(1-t)*s.length/reach):0;
  const center=1-wa-wb;
  const oa=wa?wa*atJoin(offset,s.base,a.shape):0,ob=wb?wb*atJoin(offset,s.base,b.shape):0;
  return [start[0]+(end[0]-start[0])*t+center*offset*s.nx+(a?oa*a.nx:0)+(b?ob*b.nx:0),
    start[1]+(end[1]-start[1])*t+center*offset*s.nz+(a?oa*a.nz:0)+(b?ob*b.nz:0)];
}
export function laneCount(e){
  const s=roadLayout(e.road);
  return s.left+s.right===1?1:e.forward?s.right:s.left;
}
export function laneOffset(e,lane=0){
  const s=roadLayout(e.road);
  if(s.left+s.right===1)return (s.hi+s.lo)/2*(e.forward?1:-1);
  return s.median*(e.forward?1:-1)+(lane+.5)*s.pitch;
}
export function bikeOffset(e){
  const s=roadLayout(e.road),shoulder=e.forward?s.shoulderR:s.shoulderL;
  return s.half-shoulder*.5;
}
export function allowedLanes(e,kind='car'){
  const n=laneCount(e),r=e.road,layout=roadLayout(r),mask=e.forward?layout.busRight:layout.busLeft;
  const available=[];
  for(let i=0;i<n;i++)if(kind==='bus'||kind==='bike'||(!r.restrictedCars&&!(mask&(1<<i))))available.push(i);
  return available;
}
export function pointAt(e,t,offset=0){
  return sectionPoint(e.segment,e.forward?t:1-t,e.forward?offset:-offset);
}
export function laneFits(e,t,lane,bodyWidth=2.6){
  const mid=laneOffset(e,lane),half=roadLayout(e.road).pitch/2;
  const a=pointAt(e,t,mid-half),b=pointAt(e,t,mid+half);
  return Math.hypot(a[0]-b[0],a[1]-b[1])>=bodyWidth;
}

// Check the same tapered surface used by the renderer. The longitudinal
// limits matter at overpasses, intersections and the ends of dead-end streets.
export function onCarriageway(edge,x,z,includeShoulder=false){
  const s=edge.segment,l=s.base;
  const key=includeShoulder?'supportSections':'driveSections';
  if(!s[key]){
    const extra=includeShoulder&&edge.road.bridge?BRIDGE_WALKWAY:0;
    const left=!includeShoulder&&edge.road.leftBikeLane?l.lo:-l.half-extra;
    const right=!includeShoulder&&edge.road.rightBikeLane?l.hi:l.half+extra;
    const taper=Math.min(.5,35/s.length);
    const stops=[...new Set([0,taper,1-taper,1])];
    s[key]=[];
    for(let i=1;i<stops.length;i++){
      const a=stops[i-1],b=stops[i];
      s[key].push([sectionPoint(s,a,left),sectionPoint(s,b,left),sectionPoint(s,b,right),sectionPoint(s,a,right)]);
    }
  }
  return s[key].some(corners=>corners.every(([ax,az],i)=>{
    const [bx,bz]=corners[(i+1)%4];
    return (bx-ax)*(z-az)-(bz-az)*(x-ax)>=-.015;
  }));
}

export const BRIDGE_WALKWAY=1.8;
export const BRIDGE_RAIL_OFFSET=1.52;
