import {drapeFace,deckRibbon} from './terrain-profile.js';
import { SURFACE } from './city-surfaces.js';
import {RIVER_LEVEL, railGap} from './driving-surfaces.js';
import { hasDeckSurface, junctionHull, laneCount, laneOffset, sectionPoint, roadPavement, railRange, railSpans, BRIDGE_WALKWAY, BRIDGE_RAIL_OFFSET, tunnelWallBases, TUNNEL_CLEARANCE } from './road-profile.js';
import { hash } from './city-buildings.js';

export function createRoadHeights(roads,elevation) {
  const special=new Map(), nodes=new Map(), ordinary=new Set();
  for(const road of roads) {
    if(!hasDeckSurface(road) && !road.tunnel) {
      for(const id of road.ids) ordinary.add(id);
      continue;
    }
    for(let i=0;i<road.p.length;i++) {
      const id=road.ids[i], p=road.p[i];
      if(!nodes.has(id)) nodes.set(id,{id,p,neighbors:new Set(),tunnel:road.tunnel,level:Math.max(1,road.layer||1)});
      const node=nodes.get(id);
      if(i) {node.neighbors.add(road.ids[i-1]);nodes.get(road.ids[i-1]).neighbors.add(id);}
    }
    special.set(road,[]);
  }

  // Bridges and bores are often split into many OSM ways. Join their node
  // profiles first, keeping the portals flush with the adjoining street.
  const visited=new Set();
  for(const node of nodes.values()) {
    if(visited.has(node.id)) continue;
    const cluster=[], ends=[], stack=[node]; visited.add(node.id);
    while(stack.length){
      const current=stack.pop(); cluster.push(current);
      if(current.neighbors.size===1 || ordinary.has(current.id)) ends.push(current);
      for(const id of current.neighbors){
        if(!visited.has(id)){visited.add(id);stack.push(nodes.get(id));}
      }
    }
    for(const n of cluster) {
      const [x,z]=n.p, ground=elevation(x,z);
      if(!ends.length){n.height=ground+(n.tunnel?-4:4);continue;}
      let nearest=Infinity,weighted=0,weight=0;
      for(const end of ends){
        const [ex,ez]=end.p, dist=Math.hypot(x-ex,z-ez);
        const influence=1/Math.max(.1,dist);
        nearest=Math.min(nearest,dist);
        weighted+=elevation(ex,ez)*influence;
        weight+=influence;
      }
      const grade=weighted/weight;
      if(n.tunnel) n.height=grade;
      else {
        const desired=Math.max(grade,ground+Math.max(4.8,Math.min(14,n.level*4.7)));
        n.height=Math.min(desired,grade+nearest*.072);
      }
    }
  }
  // A DEM samples riverbanks below the deck. Burnside's closed bascule is
  // level across the channel. Model its 64 ft navigational clearance at the
  // local river datum, plus a deck allowance, and grade the two approaches.
  const burnside=roads.filter(r=>r.bridge && r.name==='Burnside Bridge');
  const spanNodes=new Set(burnside.flatMap(r=>r.ids));
  // The two divided approach decks carry West Burnside Street over NW 1st.
  // Anchor the grade on their embankment, beyond the low sidewalk underneath.
  burnside.push(...roads.filter(r=>r.bridge&&r.name==='West Burnside Street'&&r.ids.some(id=>spanNodes.has(id))));
  const span=burnside.flatMap(r=>r.p).sort((a,b)=>a[0]-b[0]);
  if(span.length){
    const west=span[0],east=span.at(-1),deck=RIVER_LEVEL+64*.3048+2;
    for(const road of burnside)road.p.forEach(([x,z],i)=>{
      const t=clamp(x<930?(x-west[0])/(930-west[0]):(east[0]-x)/(east[0]-1038),0,1);
      const abut=x<930?west:east;
      const base=elevation(...abut);
      nodes.get(road.ids[i]).height=ordinary.has(road.ids[i])?elevation(x,z):base+(deck-base)*t*t*(3-2*t);
    });
  }
  // The lidar surface between the abutments is the freeway below. Anchor
  // Burnside on open street pavement at the two ends of the approach ways.
  const east=nodes.get(40415185),west=nodes.get(40492017);
  if(east&&west){
    const [x,z]=east.p,dx=west.p[0]-x,dz=west.p[1]-z;
    const a=elevation(x,z),b=elevation(...west.p);
    for(const id of [east.id,1637105100,1637105096,west.id]){
      const n=nodes.get(id);
      if(n)n.height=a+(b-a)*clamp(((n.p[0]-x)*dx+(n.p[1]-z)*dz)/(dx*dx+dz*dz),0,1);
    }
  }
  // At the Sylvan interchange the bare-earth raster samples the two upper
  // ramps at the tunnel mouths. Estimate the lower ramp independently from
  // exposed pavement 14 m outside both portals, preserving the upper surfaces.
  const approaches=new Map(),cutApproaches=new WeakSet();
  const bore=roads.find(r=>r.wayId===30326231);
  const entry=roads.find(r=>r.wayId===15740473),exit=roads.find(r=>r.wayId===1024568513);
  if(bore&&entry&&exit){
    const [a,b]=bore.p,dx=b[0]-a[0],dz=b[1]-a[1],length=Math.hypot(dx,dz);
    const ux=dx/length,uz=dz/length,reach=14;
    const start=elevation(a[0]-ux*reach,a[1]-uz*reach),end=elevation(b[0]+ux*reach,b[1]+uz*reach);
    const floor=station=>start+(end-start)*(station+reach)/(length+2*reach);
    nodes.get(bore.ids[0]).height=floor(0);nodes.get(bore.ids.at(-1)).height=floor(length);
    for(const [road,index,portal] of [[entry,entry.p.length-2,0],[exit,0,length]]){
      const segment=road.segments?.[index];
      if(!segment)continue;
      cutApproaches.add(segment);
      approaches.set(road,{index,sample(x,z){
        const station=(x-a[0])*ux+(z-a[1])*uz;
        const blend=clamp((Math.abs(station-portal)-5)/(reach-5),0,1);
        if(blend===1)return elevation(x,z);
        return floor(station)+(elevation(x,z)-floor(station))*blend*blend*(3-2*blend);
      }});
    }
  }
  for(const [road,heights] of special) for(const id of road.ids) heights.push(nodes.get(id).height);
  // SW Park Way is a single two-node bridge. Interpolating its endpoints
  // across the terrain cut put the deck less than two metres above OR 217.
  // Carry a continuous profile from the two adjoining ground-level streets.
  const parkWay=new Set([103566501,32249348,32249349]);
  const bankA=nodes.get(38699888)?.p,bankB=nodes.get(38718539)?.p;
  let parkGrade;
  if(bankA&&bankB){
    const [ax,az]=bankA,dx=bankB[0]-ax,dz=bankB[1]-az,length=Math.hypot(dx,dz);
    const from=elevation(ax,az),to=elevation(...bankB);
    const deck=elevation(ax+dx/2,az+dz/2)+5.6;
    parkGrade=(x,z)=>{
      const along=clamp(((x-ax)*dx+(z-az)*dz)/length,0,length);
      return Math.min(deck,from+.06*along,to+.09*(length-along));
    };
  }
  function at(road,x,z,i) {
    if(parkGrade&&parkWay.has(road.wayId))return Math.max(parkGrade(x,z),elevation(x,z))+.2;
    if(!special.has(road)){
      const approach=approaches.get(road);
      return (approach&&(i===undefined||i===approach.index)?approach.sample(x,z):elevation(x,z))+.2;
    }
    const p=road.p, heights=special.get(road);
    let best=Infinity,h=heights[0];
    const start=i===undefined?0:i, end=i===undefined?p.length-1:i+1;
    for(let j=start;j<end;j++) {
      const a=p[j], b=p[j+1],dx=b[0]-a[0],dz=b[1]-a[1];
      const t=Math.max(0,Math.min(1,((x-a[0])*dx+(z-a[1])*dz)/(dx*dx+dz*dz||1)));
      const dist=(x-a[0]-t*dx)**2+(z-a[1]-t*dz)**2;
      if(dist<best){best=dist;h=heights[j]+(heights[j+1]-heights[j])*t;}
    }
    return (hasDeckSurface(road)?Math.max(h,elevation(x,z)):h)+.2;
  }
  at.cutApproaches=cutApproaches;
  at.terrainGrid=elevation.grid;
  at.terrainAt=elevation;
  return at;
}

const clamp=(v,lo,hi)=>Math.min(hi,Math.max(lo,v));
// Both the markings and walkable paths use the exact endpoints used by the
// pedestrian network, including oblique crossings and paths between streets.
export function addPedestrianSurface(batch,segment,ctx,crossing) {
  const {a,b,road}=segment, dx=b[0]-a[0], dz=b[1]-a[1], length=Math.hypot(dx,dz);
  if(length<.1)return;
  const ux=dx/length,uz=dz/length;
  const halfWidth=crossing?1.55:.91;
  function point(s,offset) {
    const x=a[0]+ux*s-uz*offset, z=a[1]+uz*s+ux*offset;
    const y=road?ctx.roadHeight(road,x,z):ctx.elevation(x,z);
    // On a road, leave a small clearance above existing road paint or the
    // sidewalk. Independent paths follow the terrain directly.
    const lift = crossing ? .079 : road ? .118 : .085;
    return [x,y+lift,z];
  }
  function ribbon(start,end,color,surface) {
    const verts=[point(start,-halfWidth),point(start,halfWidth),point(end,halfWidth),point(end,-halfWidth)];
    const height=road?(x,z)=>ctx.elevation(x,z)+.2:ctx.elevation;
    const lift=crossing ? .079 : road ? .118 : .085;
    drapeFace(batch,verts,road?.tunnel?null:ctx.elevation.grid,height,lift,color,surface,Boolean(road&&hasDeckSurface(road)));
  }
  if(crossing) {
    const count=Math.max(1,Math.round(length/1.12)),pitch=length/count;
    for(let i=0;i<count;i++) ribbon((i+.24)*pitch,(i+.76)*pitch,0xf3eee2,SURFACE.plain);
  } else {
    const count=Math.max(1,Math.ceil(length/5));
    for(let i=0;i<count;i++) ribbon(i*length/count,(i+1)*length/count,0xc9c4b4,SURFACE.concrete);
  }
}

function isTransitBoundary(index,layout){
  const positive=index>layout.left+layout.center;
  const mask=positive?layout.busRight:layout.busLeft;
  const lane=positive?index-layout.left-layout.center:layout.left-index;
  return lane>0 && Boolean(mask & (1<<lane))!==Boolean(mask & (1<<(lane-1)));
}

export function addRoad(batch,{road,i,from,to},ctx,detail) {
  const [a,b]=[road.p[i],road.p[i+1]];
  const dx=b[0]-a[0], dz=b[1]-a[1], len=Math.hypot(dx,dz);
  if(len<.08) return;
  const ux=dx/len,uz=dz/len,nx=-uz,nz=ux;
  const segment=road.segments[i],layout=segment.base,hw=layout.half;
  const end=to*len,start=from*len;
  function point(s,offset,h) {
    const [x,z]=sectionPoint(segment,s/len,offset);
    const y=hasDeckSurface(road)||road.tunnel?ctx.roadHeight(road,a[0]+ux*s,a[1]+uz*s,i):ctx.roadHeight(road,x,z,i);
    return [x,y+h,z];
  }
  const deck=hasDeckSurface(road);
  const cut=ctx.roadHeight.cutApproaches?.has(segment);
  const grid=road.tunnel||cut?null:ctx.elevation.grid;
  const roadY=(x,z)=>ctx.elevation(x,z)+.2;
  function strip(s,e,l,r,h,color,surface=-1,step=12) {
    s=Math.max(start,s);e=Math.min(end,e);if(e<=s+.02 || r<=l)return;
    const cuts=[s,...segment.cuts.map(t=>t*len).filter(v=>v>s&&v<e),e];
    let prevL=point(s,l,h),prevR=point(s,r,h);
    for(let k=1;k<cuts.length;k++){
      const first=cuts[k-1],length=cuts[k]-first,count=Math.max(1,Math.ceil(length/step));
      for(let j=1;j<=count;j++){
        const at=first+length*j/count,L=point(at,l,h),R=point(at,r,h);
        const verts=[prevL,prevR,R,L];
        if((deck||cut)&&l>=-hw-(road.bridge?BRIDGE_WALKWAY:0)&&r<=hw+(road.bridge?BRIDGE_WALKWAY:0))deckRibbon(batch,verts,rows,grid,roadY,h,color,surface);
        else drapeFace(batch,verts,grid,roadY,h,color,surface,deck);
        prevL=L;prevR=R;
      }
    }
  }
  const urban=!/motorway|trunk|service|track/.test(road.kind);
  const freeway=/motorway|trunk/.test(road.kind);
  const [marginA,marginB]=segment.trim;
  const ground=road.tunnel?0x565859:freeway?0x65696b:0x666968;
  const pavement=roadPavement(road,segment,ctx.roadHeight).tiles;
  const rows=pavement[Math.round(from*pavement.length)];
  for(let k=1;k<rows.length;k++){
    const [left,right]=rows[k-1],[nextLeft,nextRight]=rows[k];
    drapeFace(batch,[left,right,nextRight,nextLeft],grid,roadY,0,ground,SURFACE.asphalt,deck);
  }
  if(cut){
    // Expose the excavated shoulder at the cut edge. The upper ramp still
    // sits on its original terrain and retains its own road and tyre heights.
    for(let k=1;k<rows.length;k++)for(const side of [0,1]){
      const a=rows[k-1][side],b=rows[k][side];
      const top=p=>[p[0],Math.max(p[1],ctx.elevation(p[0],p[2])),p[2]];
      if(top(a)[1]-a[1]>.02||top(b)[1]-b[1]>.02)batch.face([a,b,top(b),top(a)],0x938679);
    }
  }
  for(const [end,junction] of (segment.junctions||[]).entries()){
    if(!junction||junction.owner.s!==segment||(end===0?from!==0:to!==1))continue;
    const ring=junctionHull(junction).map(([x,z])=>[x,roadY(x,z)-.012,z]);
    // Just below the adjoining pavement to avoid coplanar surfaces at overlaps.
    for(let j=1;j<ring.length-1;j++)
      drapeFace(batch,[ring[0],ring[j+1],ring[j]],grid,roadY,-.012,ground,SURFACE.asphalt);
  }
  if(urban || road.bridge) {
    const sidewalk=road.bridge?BRIDGE_WALKWAY:1.85;
    for(const side of [-1,1]){
      const [low,high]=railRange(segment,side),slot=side>0?1:0;
      const begin=Math.max(marginA,low,segment.sidewalkTrim?.[0][slot]||0);
      const finish=Math.min(len-marginB,high,len-(segment.sidewalkTrim?.[1][slot]||0));
      const offsets=[side*hw,side*(hw+sidewalk)].sort((a,b)=>a-b);
      strip(begin,finish,...offsets,.095,0xc9c4b4,SURFACE.concrete);
      const kerb=[side*(hw-.08),side*(hw+.2)].sort((a,b)=>a-b);
      strip(begin,finish,...kerb,.105,0xe0d8c4);
    }
  }
  if(!detail) return;
  const lanes=layout.left+layout.center+layout.right;
  for(let j=1;j<lanes;j++) {
    const offset=layout.lo+layout.pitch*j;
    if(layout.center&&(j===layout.left||j===layout.left+layout.center)){
      const inside=j===layout.left?1:-1;
      strip(marginA,len-marginB,offset-inside*.13-.07,offset-inside*.13+.07,.039,0xeac369);
      const origin=segment.sign===1?-segment.phase:segment.phase-3.2;
      for(let s=origin+Math.floor((Math.max(start,marginA)-origin)/9)*9;s<len-marginB&&s<end;s+=9)
        strip(Math.max(s,marginA),Math.min(s+3.2,len-marginB),offset+inside*.13-.07,offset+inside*.13+.07,.039,0xeac369);
    }else if(!road.oneway && j===layout.left){
      for(const o of [-.13,.13]) strip(marginA,len-marginB,offset+o-.07,offset+o+.07,.039,0xeac369);
    } else if (isTransitBoundary(j,layout)) {
      strip(marginA,len-marginB,offset-.10,offset+.10,.045,0xe0ded1);
    } else {
      const origin=segment.sign===1?-segment.phase:segment.phase-3.2;
      for(let s=origin+Math.floor((Math.max(start,marginA)-origin)/9)*9;s<len-marginB && s<end;s+=9){
        strip(Math.max(s,marginA),Math.min(s+3.2,len-marginB),offset-.07,offset+.07,.045,0xe0ded1);
      }
    }
  }
  for(const {edge,t} of segment.stopBars||[]){
    const sign=edge.forward?1:-1,s=(edge.forward?t:1-t)*len;
    const lo=sign*(laneOffset(edge,0)-layout.pitch/2+.12);
    const hi=sign*(laneOffset(edge,laneCount(edge)-1)+layout.pitch/2-.12);
    strip(s-.19,s+.19,Math.min(lo,hi),Math.max(lo,hi),.068,0xf5f2e7);
  }
  for(const side of [-1,1]) {
    const bike=side<0?road.leftBikeLane:road.rightBikeLane;
    if(freeway || road.bridge || bike) {
      const o=bike?(side<0?layout.lo:layout.hi):(hw-.35)*side;
      strip(marginA,len-marginB,o-.09,o+.09,.045,0xe6dfc9);
      if(bike && road.bridge)strip(marginA,len-marginB,o+side*.43-.07,o+side*.43+.07,.045,0xe6dfc9);
    }
  }
  if(road.bridge) {
    const c= /broadway/i.test(road.name)?0x9d5648:0x687a72;
    for(const side of [-1,1]) for(const [low,high] of railSpans(road,segment,side,ctx.roadHeight)) {
      const o=side*(hw+BRIDGE_RAIL_OFFSET);
      const begin=Math.max(start,low),finish=Math.min(end,high);
      if(begin>=finish)continue;
      const pieces=Math.ceil((finish-begin)/3);
      let foot=point(begin,o,0);
      for(let j=1;j<=pieces;j++){
        const other=point(begin+(finish-begin)*j/pieces,o,0);
        batch.face([foot,other,[other[0],other[1]-.85,other[2]],[foot[0],foot[1]-.85,foot[2]]],0x84867c);
        if(railGap(ctx.gaps||[],(foot[0]+other[0])/2,(foot[1]+other[1])/2,(foot[2]+other[2])/2)){foot=other;continue;}
        for(const h of [.48,1.12]){
          const A=[foot[0],foot[1]+h,foot[2]],B=[other[0],other[1]+h,other[2]];
          batch.face([A,[A[0],A[1]+.13,A[2]],[B[0],B[1]+.13,B[2]],B],c);
        }
        foot=other;
      }
      for(let s=Math.ceil(begin/4)*4;s<finish;s+=4) {
        const [px,py,pz]=point(s,o,0);
        if(!railGap(ctx.gaps||[],px,py,pz))batch.box(px,py,pz,.16,1.25,.16,c);
      }
    }
  }
  if(road.tunnel) {
    const walls=tunnelWallBases(road,segment,from,to,ctx.roadHeight);
    const up=p=>[p[0],p[1]+TUNNEL_CLEARANCE,p[2]];
    for(const [a,b] of walls)batch.face([a,b,up(b),up(a)],0x9b9b91,SURFACE.concrete);
    const [[left,l2],[right,r2]]=walls;
    batch.face([up(left),up(l2),up(r2),up(right)],0x777c75);
    for(let s=Math.ceil(start/22)*22;s<end;s+=22){
      const p=point(s,-hw+.3,5.15);batch.box(p[0],p[1],p[2],.45,.1,1.4,0xffdf9c);
    }
  }
  if(urban && !road.bridge && !road.tunnel && len>27) {
    const seed=hash(a[0],a[1]), side=seed>.5?1:-1;
    const at= len*.5;
    const slot=side>0?1:0;
    if(at>=start && at<end && at>=(segment.sidewalkTrim?.[0][slot]||0) && at<=len-(segment.sidewalkTrim?.[1][slot]||0)) {
      const [px,py,pz]=point(at,side*(hw+1.22),.1);
      if(seed>.51) {
        batch.box(px,py,pz,.16,5.6,.16,0x63716a);
        const yaw=Math.atan2(nz,nx);
        batch.box(px-nx*side*.72,py+5.45,pz-nz*side*.72,1.6,.13,.15,0x65726a,yaw);
        batch.box(px-nx*side*1.35,py+5.37,pz-nz*side*1.35,.76,.16,.38,0xc7c5b6,yaw);
      } else if(seed<.18) {
        batch.box(px,py,pz,.58,.95,.55,0x496655);
        batch.box(px,py+.94,pz,.61,.11,.58,0x364e43);
      }
    }
  }
}
