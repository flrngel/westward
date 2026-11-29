// All lateral distances use metres, positive to the right of the mapped way.
// Lane indices count out from the median in the driver's direction of travel.
const clamp=(v,lo,hi)=>Math.min(hi,Math.max(lo,v));
const layouts=new WeakMap();
export function roadLayout(road){
  if(layouts.has(road))return layouts.get(road);
  const freeway=/motorway|trunk/.test(road.kind);
  const n=road.lanes||(freeway?3:road.kind==='service'?1:2);
  // A shared turning lane occupies pavement but belongs to neither traffic stream.
  const reported=road.forwardLanes!==undefined&&road.backwardLanes!==undefined;
  const center=road.oneway?0:clamp(road.centerLanes??(reported?n-road.forwardLanes-road.backwardLanes:0),0,n-1);
  const through=n-center;
  const left=road.oneway===1?0:road.oneway===-1?through:
    clamp(road.backwardLanes??(through-(road.forwardLanes??Math.ceil(through/2))),0,through);
  const pitch=freeway?3.65:3.2;
  const layout=section(left,through-left,pitch,road.leftBikeLane?2.25:.7,road.rightBikeLane?2.25:.7,center);
  layout.singleShared=!road.oneway&&n===1;
  if(layout.singleShared)layout.median=(layout.lo+layout.hi)/2;
  const transit=(dir,count)=>road[dir+'BusMask']||(road[dir+'CurbBus']?1<<(count-1):0);
  layout.busLeft=left?transit('backward',left):0;
  layout.busRight=n-left?transit('forward',n-left):0;
  layouts.set(road,layout);
  return layout;
}
function section(left,right,pitch,shoulderL,shoulderR,center=0){
  const half=((left+center+right)*pitch+shoulderL+shoulderR)/2;
  const lo=-half+shoulderL,hi=half-shoulderR;
  const innerL=lo+left*pitch,innerR=innerL+center*pitch;
  return {left,right,center,pitch,shoulderL,shoulderR,half,lo,hi,innerL,innerR,median:(innerL+innerR)/2};
}
function flip(s){
  return {...section(s.right,s.left,s.pitch,s.shoulderR,s.shoulderL,s.center),singleShared:s.singleShared,median:-s.median,busLeft:s.busRight,busRight:s.busLeft};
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
      const s={a,b,length,nx,nz,base,join:[],next:[],trim:[0,0],phase:null};
      r.segments.push(s);segments.push(s);
      add(r.ids[i],{s,end:0,road:r});add(r.ids[i+1],{s,end:1,road:r});
    }
  }
  function join(first,second){
    const {s:a,end:i}=first,{s:b,end:j}=second,sign=i===j?-1:1;
    const dot=sign*(a.nx*b.nx+a.nz*b.nz);
    if(dot<-.55)return;
    const nx=(a.nx+sign*b.nx)/(1+dot),nz=(a.nz+sign*b.nz)/(1+dot);
    const p=a.base,q=sign===1?b.base:flip(b.base);
    // Keep through lanes at full width. An extra outside lane tapers into the
    // curb line on the wider approach; both meshes share this exact cross section.
    const single=p.singleShared&&q.singleShared;
    const shared=section(single?p.left:Math.min(p.left,q.left),single?p.right:Math.min(p.right,q.right),(p.pitch+q.pitch)/2,
      (p.shoulderL+q.shoulderL)/2,(p.shoulderR+q.shoulderR)/2,Math.min(p.center,q.center));
    if(shared.left+shared.right===0)return;
    shared.singleShared=Boolean((p.singleShared||q.singleShared)&&shared.left+shared.right===1);
    if(shared.singleShared)shared.median=(shared.lo+shared.hi)/2;
    if(curbBus(p.busLeft,p.left)&&curbBus(q.busLeft,q.left))shared.busLeft=1<<(shared.left-1);
    if(curbBus(p.busRight,p.right)&&curbBus(q.busRight,q.right))shared.busRight=1<<(shared.right-1);
    a.join[i]={nx,nz,shape:shared}; b.join[j]={nx:nx*sign,nz:nz*sign,shape:sign===1?shared:flip(shared)};
    a.next[i]={s:b,end:j};b.next[j]={s:a,end:i};
  }
  const setbacks=[];
  for(const arms of ends.values()){
    if(arms.length===2){join(...arms);continue;}
    if(arms.length<3)continue;
    // At a junction pair facing continuations, including independently mapped
    // ways and ways whose OSM direction flips. Each arm belongs to one pair.
    const candidates=[];
    for(let i=0;i<arms.length;i++)for(let j=i+1;j<arms.length;j++){
      const a=arms[i],b=arms[j],sign=a.end===b.end?-1:1;
      const dot=sign*(a.s.nx*b.s.nx+a.s.nz*b.s.nz);
      const named=a.road===b.road||Boolean(a.road.name&&a.road.name===b.road.name)||Boolean(a.road.ref&&a.road.ref===b.road.ref);
      if((named&&dot>.50)||(!named&&dot>.97&&a.road.kind===b.road.kind))
        candidates.push({a,b,rank:dot+(named?1:0)});
    }
    for(const {a,b} of candidates.sort((a,b)=>b.rank-a.rank)){
      if(!a.s.next[a.end]&&!b.s.next[b.end])join(a,b);
    }
    for(const arm of arms){
      let clearance=2.5;
      for(const other of arms){
        if(other===arm||arm.s.next[arm.end]?.s===other.s)continue;
        const sine=Math.abs(arm.s.nx*other.s.nz-arm.s.nz*other.s.nx);
        clearance=Math.max(clearance,Math.min(22,other.s.base.half/Math.max(.35,sine)+.6));
      }
      setbacks.push({arm,clearance});
    }
  }
  for(let {arm,clearance} of setbacks){
    let s=arm.s,entry=arm.end;
    while(s&&clearance>.01){
      s.trim[entry]=Math.max(s.trim[entry],clearance);
      clearance-=s.length;
      const next=s.next[1-entry];s=next?.s;entry=next?.end;
    }
  }
  // Carry width changes past short shape segments. A turn pocket must not
  // narrow to zero within a metre just because OSM placed a node there.
  const equalShape=(a,b)=>a.left===b.left&&a.center===b.center&&a.right===b.right&&
    a.pitch===b.pitch&&a.shoulderL===b.shoulderL&&a.shoulderR===b.shoulderR;
  for(const segment of segments)for(let end=0;end<2;end++){
    let s=segment,entry=end,shape=s.join[entry]?.shape,distance=0;
    if(!shape)continue;
    const mate=s.next[entry],opposite=mate.end===entry?flip(mate.s.base):mate.s.base;
    if(equalShape(s.base,opposite)||(s.base.singleShared&&opposite.singleShared&&s.base.half===opposite.half))continue;
    while(distance<35){
      s.tapers??=[];s.tapers[entry]={shape,distance};
      distance+=s.length;
      const exit=1-entry,next=s.next[exit];
      if(!next||distance>=35)break;
      const reversed=exit===next.end;
      if(!equalShape(s.base,reversed?flip(next.s.base):next.s.base))break;
      if(reversed)shape=flip(shape);
      s=next.s;entry=next.end;
    }
  }
  for(const s of segments){
    const normal=Math.min(.5,35/s.length);
    const cuts=[0,normal,1-normal,1];
    if(s.tapers?.[0])cuts.push(clamp((35-s.tapers[0].distance)/s.length,0,1));
    if(s.tapers?.[1])cuts.push(clamp(1-(35-s.tapers[1].distance)/s.length,0,1));
    s.cuts=[...new Set(cuts)].sort((a,b)=>a-b);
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
  if(shape.singleShared){
    if(base.singleShared)return shape.lo+(offset-base.lo)*(shape.hi-shape.lo)/(base.hi-base.lo);
    if(offset<=base.median)return shape.lo+(offset-base.lo)*(shape.median-shape.lo)/(base.median-base.lo);
    return shape.median+(offset-base.median)*(shape.hi-shape.median)/(base.hi-base.median);
  }
  const scale=shape.pitch/base.pitch;
  // A curbside transit lane continues through a general-purpose lane drop.
  const keepLeft=shape.busLeft?shape.pitch:0,keepRight=shape.busRight?shape.pitch:0;
  if(keepLeft && offset<base.lo+base.pitch)return shape.lo+(offset-base.lo)*scale;
  if(keepRight && offset>base.hi-base.pitch)return shape.hi+(offset-base.hi)*scale;
  if(base.center&&offset>=base.innerL&&offset<=base.innerR)
    return shape.innerL+(offset-base.innerL)*shape.center/base.center*scale;
  const shift=offset<=base.innerL?shape.innerL-base.innerL*scale:shape.innerR-base.innerR*scale;
  return clamp(offset*scale+shift,shape.lo+keepLeft,shape.hi-keepRight);
}
export function sectionPoint(s,t,offset){
  const a=s.join[0],b=s.join[1],start=s.a,end=s.b;
  // Blend into the common end frame over at most 35 m on either side.
  const reach=Math.min(35,s.length*.5);
  const wa=a?Math.max(0,1-t*s.length/reach):0,wb=b?Math.max(0,1-(1-t)*s.length/reach):0;
  let shift=offset;
  if(s.tapers){
    const [left,right]=s.tapers;
    let u=left?Math.max(0,1-(left.distance+t*s.length)/35):0;
    let v=right?Math.max(0,1-(right.distance+(1-t)*s.length)/35):0;
    if(u+v>1){u=(1-v)/(2-u-v);v=1-u;}
    shift=offset*(1-u-v)+(u?u*atJoin(offset,s.base,left.shape):0)+(v?v*atJoin(offset,s.base,right.shape):0);
  }
  const nx=(1-wa-wb)*s.nx+(a?wa*a.nx:0)+(b?wb*b.nx:0);
  const nz=(1-wa-wb)*s.nz+(a?wa*a.nz:0)+(b?wb*b.nz:0);
  return [start[0]+(end[0]-start[0])*t+shift*nx,start[1]+(end[1]-start[1])*t+shift*nz];
}
export function laneCount(e){
  const s=roadLayout(e.road);
  return s.left+s.center+s.right===1?1:e.forward?s.right:s.left;
}
export function laneOffset(e,lane=0){
  const s=roadLayout(e.road);
  if(s.left+s.center+s.right===1)return (s.hi+s.lo)/2*(e.forward?1:-1);
  return (e.forward?s.innerR:-s.innerL)+(lane+.5)*s.pitch;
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
    const stops=s.cuts;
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
