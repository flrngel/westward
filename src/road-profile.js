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
  const ends=new Map(),segments=[],aliases=new Map();
  const canonical=id=>{while(aliases.has(id))id=aliases.get(id);return id;};
  // Rounding an OSM extract to decimetres occasionally collapses a connected
  // pair to exactly the same point. Weld only consecutive points of a way.
  for(const r of roads)for(let i=1;i<r.p.length;i++){
    if(r.p[i][0]!==r.p[i-1][0]||r.p[i][1]!==r.p[i-1][1])continue;
    const a=canonical(r.ids[i-1]),b=canonical(r.ids[i]);
    if(a!==b)aliases.set(b,a);
  }
  const add=(id,end)=>{if(!ends.has(id))ends.set(id,[]);ends.get(id).push(end);};
  for(const r of roads){
    r.segments=[];
    for(let i=0;i<r.p.length-1;i++){
      const a=r.p[i],b=r.p[i+1],dx=b[0]-a[0],dz=b[1]-a[1],length=Math.hypot(dx,dz);
      if(length<.08){r.segments.push(null);continue;}
      const base=roadLayout(r),nx=-dz/length,nz=dx/length;
      const s={a,b,road:r,index:i,length,nx,nz,base,join:[],next:[],trim:[0,0],phase:null};
      r.segments.push(s);segments.push(s);
      add(canonical(r.ids[i]),{s,end:0,road:r});add(canonical(r.ids[i+1]),{s,end:1,road:r});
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
  const setbacks=[],forks=[];
  for(const arms of ends.values()){
    if(arms.length===2){join(...arms);continue;}
    if(arms.length<3)continue;
    // Incident ways meet at one mapped, at-grade node. Fill corners between
    // their curb mouths without linking roads that merely cross in projection.
    if(arms.every(a=>!a.road.bridge&&!a.road.tunnel&&(a.road.layer||0)===(arms[0].road.layer||0))){
      const junction={arms,owner:arms[0]};
      for(const arm of arms)(arm.s.junctions??=[])[arm.end]=junction;
    }
    // A divided road's two carriageways often share one centerline node with
    // an undivided stem, sometimes with a side street attached at the same node.
    const outbound=a=>(a.road.oneway===1)===(a.end===0);
    const reserved=new Set();
    for(const stem of arms){
      if(stem.road.oneway||stem.road.tunnel)continue;
      const branches=arms.filter(a=>a.road.oneway&&!a.road.tunnel&&a.road.kind===stem.road.kind&&
        (stem.road.bridge || (a.road.layer===stem.road.layer && stem.road.name && a.road.name===stem.road.name))&&
        (a.end===stem.end?-1:1)*(a.s.nx*stem.s.nx+a.s.nz*stem.s.nz)>.62);
      if(branches.length!==2||outbound(branches[0])===outbound(branches[1]))continue;
      if(!stem.road.bridge && branches.some(a=>{
        const right=outbound(a)===(stem.end===1);
        const through=right?stem.s.base.right:stem.s.base.left;
        return !through||a.s.base.left+a.s.base.right<through;
      }))continue;
      reserved.add(stem);
      for(const arm of branches){
        reserved.add(arm);forks.push({arm,stem,towardRight:outbound(arm)===(stem.end===1)});
      }
      break;
    }
    // At a junction pair facing continuations, including independently mapped
    // ways and ways whose OSM direction flips. Each arm belongs to one pair.
    const candidates=[];
    for(let i=0;i<arms.length;i++)for(let j=i+1;j<arms.length;j++){
      const a=arms[i],b=arms[j],sign=a.end===b.end?-1:1;
      // At a multi-arm junction one one-way exit cannot account for both
      // streams of a two-way approach. Keep both mouths open to the junction.
      // Paired one-way forks are fitted to each side of the stem above.
      if(Boolean(a.road.oneway)!==Boolean(b.road.oneway))continue;
      const dot=sign*(a.s.nx*b.s.nx+a.s.nz*b.s.nz);
      const named=a.road===b.road||Boolean(a.road.name&&a.road.name===b.road.name)||Boolean(a.road.ref&&a.road.ref===b.road.ref);
      if(!reserved.has(a)&&!reserved.has(b)&&((named&&dot>.50)||(!named&&dot>.97&&a.road.kind===b.road.kind)))
        candidates.push({a,b,rank:dot+(named?1:0)});
    }
    for(const {a,b} of candidates.sort((a,b)=>b.rank-a.rank)){
      if(!a.s.next[a.end]&&!b.s.next[b.end])join(a,b);
    }
    for(const arm of arms){
      const openMedian=reserved.has(arm)&&!arm.road.bridge;
      let clearance=openMedian?0:2.5;
      for(const other of arms){
        if(other===arm||arm.s.next[arm.end]?.s===other.s)continue;
        if(openMedian&&reserved.has(other))continue;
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
  for(const {arm,stem,towardRight} of forks){
    const {s,end}=arm,parent=stem.s,l=parent.base;
    const branch=s.base,insideShoulder=arm.road.oneway===1?branch.shoulderL:branch.shoulderR;
    const offsets=stem.road.bridge?(towardRight?[l.median,l.half]:[-l.half,l.median]):
      towardRight?[Math.max(l.median,l.innerR-insideShoulder),l.innerR,l.hi,l.half]:
        [-l.half,l.lo,l.innerL,Math.min(l.median,l.innerL+insideShoulder)];
    if(s.nx*parent.nx+s.nz*parent.nz<0)offsets.reverse();
    const targets=offsets.map(o=>sectionPoint(parent,stem.end,o));
    const stations=targets.length===2?[-branch.half,branch.half]:[-branch.half,branch.lo,branch.hi,branch.half];
    // Keep the through lanes at full width where a divided road fans out.
    // Additional curb lanes start at the outer stripe, then open downstream.
    const through=towardRight?l.right:l.left;
    if(!stem.road.bridge&&branch.left+branch.right>through){
      const forward=arm.road.oneway===1;
      stations.splice(2,0,forward?branch.lo+through*branch.pitch:branch.hi-through*branch.pitch);
      targets.splice(2,0,targets[forward?2:1]);
    }
    const reach=Math.min(s.length,35);
    s.forks??=[];
    s.forks[end]={targets,stations,reach,inside:arm.road.oneway===1?-1:1};
    s.cuts=[...new Set([...s.cuts,end===0?reach/s.length:1-reach/s.length])].sort((a,b)=>a-b);
  }
  for(let i=0;i<forks.length;i+=2)separateCarriageways(forks[i].arm,forks[i+1].arm);
  for(const arms of ends.values()){
    if(arms.length<3||!arms[0].s.junctions?.[arms[0].end])continue;
    for(let i=0;i<arms.length;i++)for(let j=i+1;j<arms.length;j++){
      const a=arms[i],b=arms[j],orientation=a.end===b.end?1:-1;
      const cosine=orientation*(a.s.nx*b.s.nx+a.s.nz*b.s.nz);
      if(cosine<0.70)continue;
      // At a shallow fork the inside sidewalk can cut across the other
      // carriageway beyond several short map segments. Test both actual
      // pavement outlines, including tapers, before placing either curb.
      const reach=Math.min(130,(a.s.base.half+b.s.base.half+3)/Math.max(.08,Math.sqrt(Math.max(0,1-cosine*cosine)))+12);
      const first=sidewalkBranch(a,reach),second=sidewalkBranch(b,reach);
      trimOverlappingSidewalk(first,second);trimOverlappingSidewalk(second,first);
    }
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
  return new Map([...aliases].map(([id])=>[id,canonical(id)]));
}

function sidewalkBranch(arm,reach){
  const result=[],visited=new Set();
  let {s,end}=arm,remaining=reach;
  while(s&&remaining>0&&!visited.has(s)&&!s.road.bridge&&!s.road.tunnel&&s.road.layer===arm.road.layer){
    const length=Math.min(s.length,remaining);
    result.push({s,end,length});visited.add(s);remaining-=length;
    if(s.junctions?.[1-end])break;
    const next=s.next[1-end];s=next?.s;end=next?.end;
  }
  return result;
}

function trimOverlappingSidewalk(branch,neighbor){
  const pavement=[];
  for(const {s} of neighbor){
    const rows=s.cuts.map(t=>[-s.base.half,s.base.half].map(off=>{
      const [x,z]=sectionPoint(s,t,off);return [x,0,z];
    }));
    for(let i=1;i<rows.length;i++)pavement.push([...rows[i-1],rows[i][1],rows[i][0]]);
  }
  for(const {s,end,length} of branch){
    for(const side of [-1,1]){
      let through=0;
      const count=Math.ceil(length/.75);
      for(let i=0;i<=count;i++){
        const distance=i*length/count,t=end+(end?-1:1)*distance/s.length;
        const inside=[-.08,.85,1.85].some(width=>{
          const [x,z]=sectionPoint(s,t,side*(s.base.half+width));
          return pavement.some(([a,b,c,d])=>triangleHeight(x,z,a,b,c)!==null||triangleHeight(x,z,a,c,d)!==null);
        });
        if(inside)through=Math.min(s.length,distance+length/count);
      }
      if(through>s.trim[end]){
        s.sidewalkTrim??=[[0,0],[0,0]];
        const slot=side>0?1:0;
        s.sidewalkTrim[end][slot]=Math.max(s.sidewalkTrim[end][slot],through);
      }
    }
  }
}

// Closely traced OSM carriageway centers can be less than one road width
// apart beyond the split. Move their inner pavement edges to a common median.
function separateCarriageways(left,right){
  function trace(arm){
    const path=[],visited=new Set();
    let s=arm.s,end=arm.end,distance=0;
    while(s&&!visited.has(s)&&distance<240&&s.road.oneway&&s.road.kind===arm.road.kind){
      path.push({s,end});visited.add(s);distance+=s.length;
      const next=s.next[1-end];s=next?.s;end=next?.end;
    }
    return path;
  }
  function align(path,other){
    for(let i=1;i<path.length;i++){
      const {s,end}=path[i],p=end?s.b:s.a,j=s.join[end];
      if(!j)continue;
      const normal=Math.hypot(j.nx,j.nz),nx=s.road.oneway*j.nx/normal,nz=s.road.oneway*j.nz/normal;
      let nearest=Infinity,move=0;
      for(const {s:o} of other){
        if((o.nx*nx+o.nz*nz)*o.road.oneway>-.65)continue;
        const dx=o.b[0]-o.a[0],dz=o.b[1]-o.a[1];
        const t=clamp(((p[0]-o.a[0])*dx+(p[1]-o.a[1])*dz)/(o.length*o.length),0,1);
        const x=p[0]-o.a[0]-dx*t,z=p[1]-o.a[1]-dz*t,d=Math.hypot(x,z);
        if(d>=nearest||d>j.shape.half+o.base.half)continue;
        nearest=d;move=Math.max(0,(j.shape.half+o.base.half-x*nx-z*nz)/2);
      }
      if(move<.01)continue;
      const prev=path[i-1],shift=[nx*move,nz*move];
      if(Math.hypot(...(s.shift?.[end]||[0,0]))>=move)continue;
      (s.shift??=[])[end]=shift;(prev.s.shift??=[])[1-prev.end]=shift;
    }
  }
  const a=trace(left),b=trace(right);align(a,b);align(b,a);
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
  t=clamp(t,0,1);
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
  let x=start[0]+(end[0]-start[0])*t+shift*nx,z=start[1]+(end[1]-start[1])*t+shift*nz;
  if(s.shift){
    const [a,b]=s.shift;
    x+=(a?.[0]||0)*(1-t)+(b?.[0]||0)*t;z+=(a?.[1]||0)*(1-t)+(b?.[1]||0)*t;
  }
  if(!s.forks)return [x,z];
  for(const [i,fork] of s.forks.entries()){
    if(!fork)continue;
    const weight=Math.max(0,1-(i===0?t:1-t)*s.length/fork.reach);
    if(!weight)continue;
    const {targets,stations}=fork,half=s.base.half;
    const band=Math.min(stations.length-2,Math.max(0,stations.findLastIndex(v=>v<=offset)));
    const left=targets[band],right=targets[band+1];
    const u=(clamp(offset,-half,half)-stations[band])/(stations[band+1]-stations[band]);
    const center=i===0?start:end;
    const extra=offset-clamp(offset,-half,half);
    const first=targets[0],last=targets.at(-1),span=Math.hypot(last[0]-first[0],last[1]-first[1]);
    x+=weight*(left[0]+(right[0]-left[0])*u+extra*(last[0]-first[0])/span-center[0]-s.nx*offset);
    z+=weight*(left[1]+(right[1]-left[1])*u+extra*(last[1]-first[1])/span-center[1]-s.nz*offset);
  }
  return [x,z];
}

// Do not run a median barrier across the shared mouth of a bridge fork.
export function railRange(s,side){
  const low=s.forks?.[0]?.inside===side?Math.max(s.trim[0],s.forks[0].reach):0;
  const high=s.length-(s.forks?.[1]?.inside===side?Math.max(s.trim[1],s.forks[1].reach):0);
  return [low,high];
}
const railSpanCache=new WeakMap();
export function railSpans(road,segment,side,height){
  let cache=railSpanCache.get(height);
  if(!cache){cache=new WeakMap();railSpanCache.set(height,cache);}
  let sides=cache.get(segment);
  if(!sides){sides=new Map();cache.set(segment,sides);}
  if(sides.has(side))return sides.get(side);
  const [lo,hi]=railRange(segment,side),offset=side*(segment.base.half+BRIDGE_RAIL_OFFSET);
  const spans=[],count=Math.ceil((hi-lo)/1.5);
  for(let i=0;i<count;i++){
    const from=lo+(hi-lo)*i/count,to=lo+(hi-lo)*(i+1)/count;
    const t=(from+to)/(2*segment.length),[x,z]=sectionPoint(segment,t,offset);
    const y=height(road,x,z,segment.index);
    const blocked=segment.railNeighbors?.some(edge=>{
      // Exclude adjoining pieces of the same deck. Compare the actual
      // triangulated pavement heights so stacked roads retain their rails.
      if(edge.road===road&&Math.abs(edge.segment.index-segment.index)<=1)return false;
      const along=(x-edge.a.x)*edge.ux+(z-edge.a.z)*edge.uz;
      const lateral=Math.abs((x-edge.a.x)*edge.uz-(z-edge.a.z)*edge.ux);
      const reach=edge.segment.base.half+3;
      if(along< -reach||along>edge.length+reach||lateral>reach)return false;
      const surface=pavementHeight(edge,x,z,height);
      return surface!==null&&Math.abs(y-surface)<1.85;
    });
    if(blocked)continue;
    if(spans.length&&spans.at(-1)[1]===from)spans.at(-1)[1]=to;
    else spans.push([from,to]);
  }
  // Leave room for a vehicle's front and rear corners at skewed merges.
  const usable=spans.map(([a,b])=>[a===lo?a:a+3,b===hi?b:b-3]).filter(([a,b])=>b>a);
  sides.set(side,usable);return usable;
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

export function junctionHull(junction){
  if(junction.hull)return junction.hull;
  const points=junction.arms.flatMap(({s,end})=>[-1,1].map(side=>sectionPoint(s,end,side*s.base.half)));
  points.sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
  const cross=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
  const half=pts=>{
    const hull=[];
    for(const p of pts){
      while(hull.length>1&&cross(hull.at(-2),hull.at(-1),p)<=1e-8)hull.pop();
      hull.push(p);
    }
    hull.pop();return hull;
  };
  junction.hull=half(points).concat(half(points.reverse()));
  return junction.hull;
}
function insideJunction(s,x,z){
  if(!s.junctions)return false;
  return s.junctions.some(j=>{
    const ring=junctionHull(j);
    if(ring.length<3)return false;
    return ring.every(([ax,az],i)=>{
      const [bx,bz]=ring[(i+1)%ring.length];
      return (bx-ax)*(z-az)-(bz-az)*(x-ax)>=-1e-7;
    });
  });
}

// Burnside's two approach pieces extend over the I-405 cut to the solid
// banks. They carry the deck grade but retain their ordinary curbs and lanes.
const burnsideDeckApproaches=new Set([44706406,150841536]);
export function hasDeckSurface(road){return road.bridge||burnsideDeckApproaches.has(road.wayId);}

export const BRIDGE_WALKWAY=1.8;
export const BRIDGE_RAIL_OFFSET=1.52;
export const roadTileCount=length=>Math.max(1,Math.ceil(length/130));
export const TUNNEL_CLEARANCE=5.5;

export function tunnelWallBases(road,s,from,to,height){
  const basePoint=(t,side)=>{
    const [x,z]=sectionPoint(s,t,side*(s.base.half+.45));
    const cx=s.a[0]+(s.b[0]-s.a[0])*t,cz=s.a[1]+(s.b[1]-s.a[1])*t;
    return [x,height(road,cx,cz,s.index),z];
  };
  return [-1,1].map(side=>[basePoint(from,side),basePoint(to,side)]);
}

// Rendering and tyre contacts consume the same world-space triangles, including
// tile boundaries, tapers and the slanted ends of bridge segments.
const surfaces=new WeakMap();
const MAX_CACHED_ROWS=24000;
export function roadPavement(road,s,height){
  let cache=surfaces.get(height);
  if(!cache){cache={segments:new Map(),rows:0};surfaces.set(height,cache);}
  const existing=cache.segments.get(s);
  if(existing){
    if(s!==cache.recent){cache.segments.delete(s);cache.segments.set(s,existing);cache.recent=s;}
    return existing;
  }
  const half=s.base.half+(road.bridge?BRIDGE_WALKWAY:0),tiles=roadTileCount(s.length);
  const pavement=[];
  let minX=Infinity,maxX=-Infinity,minZ=Infinity,maxZ=-Infinity;
  function row(t){
    const cx=s.a[0]+(s.b[0]-s.a[0])*t,cz=s.a[1]+(s.b[1]-s.a[1])*t;
    return [-half,half].map(offset=>{
      const [x,z]=sectionPoint(s,t,offset);
      const y=hasDeckSurface(road)||road.tunnel?height(road,cx,cz,s.index):height(road,x,z,s.index);
      minX=Math.min(minX,x);maxX=Math.max(maxX,x);minZ=Math.min(minZ,z);maxZ=Math.max(maxZ,z);
      return [x,y,z];
    });
  }
  for(let i=0;i<tiles;i++){
    const from=i/tiles,to=(i+1)/tiles,rows=[row(from)];
    const cuts=[from,...s.cuts.filter(t=>t>from&&t<to),to];
    for(let k=1;k<cuts.length;k++){
      const a=cuts[k-1],b=cuts[k],steps=Math.ceil((b-a)*s.length/(height.cutApproaches?.has(s)?2:12));
      for(let j=1;j<=steps;j++)rows.push(row(a+(b-a)*j/steps));
    }
    pavement.push(rows);
  }
  const count=pavement.reduce((n,rows)=>n+rows.length,0);
  const mesh={tiles:pavement,minX,maxX,minZ,maxZ,rows:count};
  if(count<=MAX_CACHED_ROWS){
    while(cache.rows+count>MAX_CACHED_ROWS){
      const oldest=cache.segments.keys().next().value;
      cache.rows-=cache.segments.get(oldest).rows;cache.segments.delete(oldest);
    }
    cache.segments.set(s,mesh);cache.rows+=count;cache.recent=s;
  }
  return mesh;
}

function triangleHeight(x,z,a,b,c){
  const bx=b[0]-a[0],bz=b[2]-a[2],cx=c[0]-a[0],cz=c[2]-a[2];
  const det=bx*cz-bz*cx;
  if(Math.abs(det)<1e-9)return null;
  const dx=x-a[0],dz=z-a[2],u=(dx*cz-dz*cx)/det,v=(bx*dz-bz*dx)/det;
  if(u< -1e-7||v< -1e-7||u+v>1+1e-7)return null;
  return a[1]+u*(b[1]-a[1])+v*(c[1]-a[1]);
}

export function pavementHeight(edge,x,z,height){
  const junctionHeight=()=>insideJunction(edge.segment,x,z)?height(edge.road,x,z,edge.segment.index)-.012:null;
  const mesh=roadPavement(edge.road,edge.segment,height);
  if(x<mesh.minX-1e-6||x>mesh.maxX+1e-6||z<mesh.minZ-1e-6||z>mesh.maxZ+1e-6)return junctionHeight();
  let highest=null;
  for(const rows of mesh.tiles){
    for(let i=1;i<rows.length;i++){
      const [a,b]=rows[i-1],[d,c]=rows[i];
      for(const y of [triangleHeight(x,z,a,b,c),triangleHeight(x,z,a,c,d)]){
        if(y===null)continue;
        if(!hasDeckSurface(edge.road)){
          return height.terrainGrid&&!edge.road.tunnel&&!height.cutApproaches?.has(edge.segment)?height.terrainAt(x,z)+.2:y;
        }
        // Tiny fork fragments may overlap. Tyres contact the visible upper face.
        highest=highest===null?y:Math.max(highest,y);
      }
    }
  }
  if(highest!==null&&height.terrainGrid)return Math.max(highest,height.terrainAt(x,z)+.2);
  return highest??junctionHeight();
}
