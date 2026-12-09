import { laneCount, laneOffset, pointAt, roadLayout, roadTileCount } from './road-profile.js';
import {trunkBlocks} from './vehicle-contact.js';
import * as THREE from 'three';
import { aerialImagery } from './imagery.js';
import { roadWidth } from './road-utils.js';
import { createSurfaceMaterial, GeometryBatch } from './city-surfaces.js';
import { createTerrain } from './city-terrain.js';
import { addBuilding, buildingInfo, hash, inRing } from './city-buildings.js';
import { addRoad, addPedestrianSurface } from './city-roads.js';
import { createLandmarks } from './city-landmarks.js';

const TILE = 240;
const keyOf = (i,j) => i+','+j;

function treeResources() {
  const geo = new THREE.IcosahedronGeometry(1,1);
  const pos=geo.getAttribute('position'), colors=[];
  for(let i=0;i<pos.count;i+=3) {
    const shade = .83+hash(i*.31,i*.24)*.17;
    for(let j=0;j<3;j++) {
      const n=i+j,x=pos.getX(n),y=pos.getY(n),z=pos.getZ(n);
      const scale=.96+hash(x+y,z)*.12;
      pos.setXYZ(n,x*scale,y*scale,z*scale);
      colors.push(shade,shade,shade);
    }
  }
  geo.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
  geo.computeVertexNormals();
  const evergreen=new THREE.ConeGeometry(1,2,9);
  const material=new THREE.MeshStandardMaterial({vertexColors:true,roughness:1});
  const pineMat=new THREE.MeshStandardMaterial({roughness:1});
  return {geo,evergreen,material,pineMat,dispose(){geo.dispose();evergreen.dispose();material.dispose();pineMat.dispose();}};
}

function addTrees(group,points,ctx,batch,full) {
  const broad=[],pines=[],palette=[0x66825a,0x73935c,0x83a16b,0x668961,0x97a86d,0x76925b];
  for(const [x,z,forest] of points) {
    const seed=hash(x,z), y=ctx.elevation(x,z);
    const h=(forest?8.2:5.4)+seed*(forest?8.5:4),r=(forest?2.5:1.95)+seed*1.7;
    const pine=forest && seed>.54, leaf=palette[Math.floor(seed*palette.length)];
    const add=(store,px,py,pz,rx,ry,rz,color)=>store.push([px,py,pz,rx,ry,rz,seed*Math.PI*2,color]);
    if(full) batch.box(x,y,z,forest?.42:.28,h*.57,.32,0x746c56);
    if(pine) {
      add(pines,x,y+h*.53,z,r,h*.44,r,0x426b55);
      add(pines,x,y+h*.74,z,r*.72,h*.37,r*.72,0x557b5d);
    } else {
      add(broad,x,y+h*.71,z,r,r*1.12,r*.9,leaf);
      if(full && seed>.2){
        add(broad,x+r*.49,y+h*.59,z+r*.23,r*.72,r*.85,r*.69,leaf);
        add(broad,x-r*.38,y+h*.61,z-r*.37,r*.75,r*.87,r*.67,leaf);
      }
    }
  }
  for(const [list,g,m] of [[broad,ctx.tree.geo,ctx.tree.material],[pines,ctx.tree.evergreen,ctx.tree.pineMat]]) {
    if(!list.length)continue;
    const mesh=new THREE.InstancedMesh(g,m,list.length),transform=new THREE.Object3D(),color=new THREE.Color();
    for(let i=0;i<list.length;i++){
      const [x,y,z,rx,ry,rz,yaw,hex]=list[i];
      transform.position.set(x,y,z);transform.scale.set(rx,ry,rz);transform.rotation.y=yaw;transform.updateMatrix();
      mesh.setMatrixAt(i,transform.matrix);mesh.setColorAt(i,color.setHex(hex));
    }
    mesh.castShadow=full;mesh.receiveShadow=true;mesh.computeBoundingSphere();group.add(mesh);
  }
}

function addRail(batch,segment,elevation) {
  const {a,b}=segment,dx=b[0]-a[0],dz=b[1]-a[1],d=Math.hypot(dx,dz);
  if(d<.1)return;
  const nx=-dz/d,nz=dx/d;
  function pt(t,o,h){
    const x=a[0]+dx*t+nx*o,z=a[1]+dz*t+nz*o;
    return [x,elevation(x,z)+h,z];
  }
  for(const side of [-.72,.72]) {
    const count=Math.max(1,Math.ceil(d/9));
    for(let i=0;i<count;i++)batch.face([pt(i/count,side-.07,.26),pt(i/count,side+.07,.26),pt((i+1)/count,side+.07,.26),pt((i+1)/count,side-.07,.26)],0x8b8e8a);
  }
}

// Generalized lane widths can put a mapped median tree, or its procedural
// canopy, directly between the driver's eye and the far-side signal head.
function clearSignalSightlines(tiles,lines,roadHeight,elevation){
  const byTile=new Map();
  for(const {edge,t,head} of lines){
    const count=laneCount(edge),center=(laneOffset(edge,0)+laneOffset(edge,count-1))/2;
    const [x,z]=pointAt(edge,t,center);
    const ax=x-60*edge.ux,az=z-60*edge.uz,dx=head[0]-ax,dz=head[1]-az,len=Math.hypot(dx,dz);
    const half=(count-1)*roadLayout(edge.road).pitch/2+.9,pad=half+5;
    const view={ax,az,ux:dx/len,uz:dz/len,len,half,road:edge.road};
    for(let i=Math.floor((Math.min(ax,head[0])-pad)/TILE);i<=Math.floor((Math.max(ax,head[0])+pad)/TILE);i++)
      for(let j=Math.floor((Math.min(az,head[1])-pad)/TILE);j<=Math.floor((Math.max(az,head[1])+pad)/TILE);j++){
        const k=keyOf(i,j);
        if(!byTile.has(k))byTile.set(k,[]);
        byTile.get(k).push(view);
      }
  }
  for(const [k,views] of byTile){
    const tile=tiles.get(k);if(!tile)continue;
    tile.trees=tile.trees.filter(([x,z,forest])=>{
      const seed=hash(x,z),radius=((forest?2.5:1.95)+seed*1.7)*1.25;
      return !views.some(v=>{
        const dx=x-v.ax,dz=z-v.az,along=dx*v.ux+dz*v.uz;
        if(along<0||along>v.len+radius)return false;
        const remaining=Math.min(1,Math.max(0,(v.len-along)/Math.max(1,v.len-60)));
        if(Math.abs(dx*v.uz-dz*v.ux)>v.half*remaining+radius)return false;
        const base=elevation(x,z),height=(forest?8.2:5.4)+seed*(forest?8.5:4);
        const sight=roadHeight(v.road,x,z)+1.35+4.5*along/v.len;
        return base<sight+.4&&base+height+radius*.2>sight-.4;
      });
    });
  }
}

export function createCity(scene,data) {
  const imagery=aerialImagery();
  const surface=createSurfaceMaterial(imagery), terrain=createTerrain(data,imagery);
  const roadHeight=terrain.roadHeight,tree=treeResources();
  const group=new THREE.Group();scene.add(group);group.add(terrain.mesh);
  const tiles=new Map(),active=new Map(),items=[],skyscrapers=new GeometryBatch();
  function tile(x,z) {
    const i=Math.floor(x/TILE),j=Math.floor(z/TILE),key=keyOf(i,j);
    if(!tiles.has(key))tiles.set(key,{i,j,key,roads:[],buildings:[],trees:[],rails:[],crossings:[],walkways:[]});
    return tiles.get(key);
  }
  for(const b of data.buildings) {
    if(b.p.length<3)continue;
    const item=buildingInfo(b);items.push(item);
    if(b.h>44) addBuilding(skyscrapers,item,terrain.elevation,true);
    else tile(item.x,item.z).buildings.push(item);
  }
  const tall=skyscrapers.mesh(surface.material);
  if(tall)group.add(tall);
  const signalLines=[];
  for(const road of data.roads) {
    for(let i=0;i<road.p.length-1;i++){
      const a=road.p[i],b=road.p[i+1],len=Math.hypot(b[0]-a[0],b[1]-a[1]);
      if(road.segments[i]?.stopBars)signalLines.push(...road.segments[i].stopBars);
      const pieces=roadTileCount(len);
      for(let j=0;j<pieces;j++){
        const mid=(j+.5)/pieces;
        tile(a[0]+(b[0]-a[0])*mid,a[1]+(b[1]-a[1])*mid).roads.push({road,i,from:j/pieces,to:(j+1)/pieces});
      }
    }
  }
  for(const crossing of data.markedCrossings||[])tile(...crossing.p).crossings.push(crossing);
  for(const {a,b,road} of data.walkableSegments||[]) {
    const dx=b[0]-a[0],dz=b[1]-a[1],pieces=Math.max(1,Math.ceil(Math.hypot(dx,dz)/130));
    for(let i=0;i<pieces;i++) {
      const start=[a[0]+dx*i/pieces,a[1]+dz*i/pieces];
      const end=[a[0]+dx*(i+1)/pieces,a[1]+dz*(i+1)/pieces];
      tile((start[0]+end[0])/2,(start[1]+end[1])/2).walkways.push({a:start,b:end,road});
    }
  }
  for(const rail of data.rails||[]) {
    if(rail.layer)continue;
    for(let i=1;i<rail.p.length;i++) {
      const a=rail.p[i-1],b=rail.p[i];tile((a[0]+b[0])/2,(a[1]+b[1])/2).rails.push({a,b});
    }
  }
  for(const [x,z] of data.trees||[])tile(x,z).trees.push([x,z,false]);
  // Mapped individual trees take precedence. Only add street trees on blocks
  // where the extract has sparse tree inventory, chiefly west of the city.
  for(const t of tiles.values()) {
    if(t.trees.length>7)continue;
    for(const seg of t.roads){
      const {road,i}=seg,a=road.p[i],b=road.p[i+1],dx=b[0]-a[0],dz=b[1]-a[1],len=Math.hypot(dx,dz);
      if(!['residential','tertiary','secondary','unclassified'].includes(road.kind)||road.bridge||road.tunnel||len<33)continue;
      for(let dist=18;dist<len-12;dist+=32){
        if(dist/len<seg.from||dist/len>=seg.to)continue;
        const side=hash(dist+a[0],a[1])>.5?1:-1,off=(roadWidth(road)/2+2.25)*side;
        t.trees.push([a[0]+dx*dist/len-dz/len*off,a[1]+dz*dist/len+dx/len*off,false]);
      }
    }
  }
  for(const area of data.areas) {
    if((area.kind!=='wood'&&area.kind!=='park') || area.p.length<3)continue;
    let minX=Infinity,maxX=-Infinity,minZ=Infinity,maxZ=-Infinity;
    for(const [x,z] of area.p){minX=Math.min(x,minX);maxX=Math.max(x,maxX);minZ=Math.min(z,minZ);maxZ=Math.max(z,maxZ);}
    const step=area.kind==='wood'?27:32;
    for(let i=Math.floor(minX/step);i*step<maxX;i++)for(let j=Math.floor(minZ/step);j*step<maxZ;j++){
      const x=(i+.1+hash(i,j)*.8)*step,z=(j+.1+hash(j,i)*.8)*step;
      if(!inRing(x,z,area.p)||(area.holes||[]).some(r=>inRing(x,z,r)))continue;
      tile(x,z).trees.push([x,z,area.kind==='wood']);
    }
  }
  clearSignalSightlines(tiles,signalLines,roadHeight,terrain.elevation);
  const landmarks=createLandmarks(data,items,terrain,roadHeight,surface.material);
  group.add(landmarks.group);
  const ctx={roadHeight,elevation:terrain.elevation,tree};
  function build(t,detail) {
    const g=new THREE.Group(),batch=new GeometryBatch();
    for(const segment of t.roads)addRoad(batch,segment,ctx,detail);
    for(const segment of t.walkways)addPedestrianSurface(batch,segment,ctx,false);
    for(const crossing of t.crossings)addPedestrianSurface(batch,crossing,ctx,true);
    for(const item of t.buildings)addBuilding(batch,item,terrain.elevation,detail);
    if(detail)for(const rail of t.rails)addRail(batch,rail,terrain.elevation);
    addTrees(g,detail?t.trees:t.trees.filter((_,i)=>!(i%2)),ctx,batch,detail);
    const mesh=batch.mesh(surface.material);
    if(mesh){mesh.castShadow=detail;g.add(mesh);}
    group.add(g);active.set(t.key,{g,detail});
  }
  function drop(key) {
    const {g}=active.get(key);group.remove(g);
    for(const mesh of g.children) {
      if(mesh.isInstancedMesh)mesh.dispose();else mesh.geometry.dispose();
    }
    active.delete(key);
  }
  let prev='',queue=[],qualityNow='studio',tileOrigin=null;
  function update(x,z,quality='studio',gaps=[]) {
    if(ctx.gaps!==gaps){
      const old=ctx.gaps||[];ctx.gaps=gaps;
      for(const [key,{detail}] of [...active]){
        const t=tiles.get(key);
        if(![...old,...gaps].some(g=>Math.abs(g.x-(t.i+.5)*TILE)<TILE && Math.abs(g.z-(t.j+.5)*TILE)<TILE))continue;
        drop(key);build(t,detail);
      }
    }
    const ci=Math.floor(x/(TILE/2)),cj=Math.floor(z/(TILE/2)),state=keyOf(ci,cj)+quality;
    if(state!==prev){
      const first=prev==='';
      prev=state;qualityNow=quality;tileOrigin={x,z,quality};
      surface.setDetail(quality==='studio'?1:.17);
      imagery.setStudio(quality==='studio',x,z);
      const fullRadius=quality==='studio'?395:260,viewRadius=quality==='studio'?1000:690;
      const need=new Set();queue=[];
      for(let i=Math.floor((x-viewRadius)/TILE);i<=Math.floor((x+viewRadius)/TILE);i++)
        for(let j=Math.floor((z-viewRadius)/TILE);j<=Math.floor((z+viewRadius)/TILE);j++){
          const key=keyOf(i,j),t=tiles.get(key);
          if(!t)continue;
          const dist=Math.hypot((i+.5)*TILE-x,(j+.5)*TILE-z);
          if(dist>viewRadius)continue;
          const detail=dist<fullRadius;
          need.add(key);
          if(active.get(key)?.detail!==detail)queue.push({t,detail,dist});
        }
      for(const key of active.keys())if(!need.has(key))drop(key);
      queue.sort((a,b)=>a.dist-b.dist);
      // Synchronously supply adjacent road geometry at spawn or teleport,
      // then fill the horizon over subsequent frames.
      while(queue.length && (queue[0].dist<185 || (first && !active.size))){
        const {t,detail}=queue.shift();
        if(active.has(t.key))drop(t.key);
        build(t,detail);
      }
    }
    const deadline=performance.now()+(qualityNow==='studio'?5:3);
    while(queue.length && performance.now()<deadline) {
      const {t,detail}=queue.shift();
      if(active.has(t.key))drop(t.key);
      build(t,detail);
    }
    return queue.length;
  }
  // Selection uses distance from the first position in a half-tile cell. A
  // branch can re-enter that cell from a different position and select more
  // detailed buildings or trees even though the restored vehicle pose matches.
  function captureTileOrigin(){return tileOrigin?{...tileOrigin}:null;}
  function restoreTileOrigin(saved,gaps){
    if(!saved)return;
    if(tileOrigin?.x===saved.x&&tileOrigin?.z===saved.z&&tileOrigin?.quality===saved.quality)return;
    prev='';
    while(update(saved.x,saved.z,saved.quality,gaps)){}
  }
  function treeContact(previous,next){
    const {x,z}=next,y=previous?.y??next.y;
    for(let i=Math.floor((x-3)/TILE);i<=Math.floor((x+3)/TILE);i++)for(let j=Math.floor((z-3)/TILE);j<=Math.floor((z+3)/TILE);j++){
      for(const [tx,tz,forest] of tiles.get(keyOf(i,j))?.trees||[]){
        const dx=tx-x,dz=tz-z;
        if(Math.abs(dx)>3||Math.abs(dz)>3||!trunkBlocks(previous,next,tx,tz))continue;
        const ground=terrain.elevation(tx,tz),seed=hash(tx,tz);
        const height=((forest?8.2:5.4)+seed*(forest?8.5:4))*.57;
        if(y+1.4>ground&&y<ground+height)return true;
      }
    }
    return false;
  }
  function dispose(){
    for(const key of active.keys())drop(key);
    scene.remove(group);terrain.dispose();landmarks.dispose();surface.dispose();imagery.dispose();tree.dispose();tall?.geometry.dispose();
  }
  return {update,captureTileOrigin,restoreTileOrigin,treeContact,elevation:terrain.elevation,roadElevation:roadHeight,dispose};
}
