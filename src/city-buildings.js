import * as THREE from 'three';
import { SURFACE } from './city-surfaces.js';

export function hash(x,z) {
  let n = Math.imul(Math.round(x*10), 374761393) + Math.imul(Math.round(z*10), 668265263);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

export function inRing(x,z,points) {
  let inside=false;
  for(let i=0,j=points.length-1;i<points.length;j=i++) {
    const [ax,az]=points[i], [bx,bz]=points[j];
    if ((az>z)!==(bz>z) && x<(bx-ax)*(z-az)/(bz-az)+ax) inside=!inside;
  }
  return inside;
}

export function buildingInfo(b) {
  let p=b.p;
  if (p.length>1 && p[0][0]===p.at(-1)[0] && p[0][1]===p.at(-1)[1]) p=p.slice(0,-1);
  let area=0, minX=Infinity, minZ=Infinity,maxX=-Infinity,maxZ=-Infinity;
  for (let i=0;i<p.length;i++){
    const [x,z]=p[i], [nx,nz]=p[(i+1)%p.length];
    area+=x*nz-nx*z;
    minX=Math.min(x,minX);maxX=Math.max(x,maxX);minZ=Math.min(z,minZ);maxZ=Math.max(z,maxZ);
  }
  if (area<0) p=p.slice().reverse();
  return {b,p,x:(minX+maxX)/2,z:(minZ+maxZ)/2,minX,minZ,maxX,maxZ,area:Math.abs(area)/2};
}

export function addBuilding(batch, item, elevation, detail) {
  const {b,p,x,z,area}=item;
  if(p.length<3 || area<3) return;
  const seed=hash(x,z);
  const h=Math.max(2,Math.min(175,b.h || 7));
  const tall=h>=44;
  const bigPink = /bancorp tower|big pink/i.test(b.name||'') || (h>130 && Math.hypot(x-326,z+305)<100);
  const house = /^(house|detached|bungalow|residential|semidetached_house)$/.test(b.kind || '') && h<=11 && area<260;
  const brickColors=[0xb27b64,0xc48c77,0xad7667,0xd19b7f,0xc68e70,0xb37c6e];
  const stoneColors=[0xd4c5aa,0xd8cfbb,0xb9bdb6,0xcfbba0,0xc7c9bf,0xd6c6b6];
  const houseColors=[0xc0ccc0,0xe2c3aa,0xaebfc6,0xd9d2be,0xc4c8b3,0xb4c2ba];
  const style=house?SURFACE.house:tall?(bigPink?SURFACE.stone:SURFACE.glass):seed<.49?SURFACE.brick:SURFACE.stone;
  const palette=house?houseColors:style===SURFACE.brick?brickColors:stoneColors;
  const wall=bigPink?0xce9d9f:style===SURFACE.glass?(seed>.5?0xb4c5c6:0xabbecb):palette[Math.floor(seed*palette.length)];
  const roofColors=[0x9c9f99,0xa5a49c,0xc1bfb2,0x919697,0xaeaca0];
  const roof=house?0x89847a:roofColors[Math.floor(seed*roofColors.length)];
  let bottom=Infinity,highest=-Infinity;
  for(const [px,pz] of p){
    const y=elevation(px,pz);
    bottom=Math.min(bottom,y);highest=Math.max(highest,y);
  }
  const base=(highest+elevation(x,z))*.5, top=base+h;
  const perFloor=house?3.0:tall?3.8:3.35;
  const facadeBase = detail && !house && h>=7 && area>=100 ? base+3.6 : bottom-.35;
  const levelCount=Math.max(1,Math.round((top-facadeBase)/perFloor));
  const root=bottom-.4;
  for(let i=0;i<p.length;i++){
    const [ax,az]=p[i],[bx,bz]=p[(i+1)%p.length];
    const length=Math.hypot(bx-ax,bz-az);
    if(length<.1)continue;
    const bays=Math.max(1,Math.round(length/(tall?2.1:house?2.8:3.0)));
    const wallFace=(lo,hi,tint,surface,u,v)=>batch.face([
      [ax,lo,az],[ax,hi,az],[bx,hi,bz],[bx,lo,bz]
    ],tint,surface,[[0,0],[0,v],[u,v],[u,0]]);
    if(facadeBase>root+.1) wallFace(root,facadeBase,0x9eaaa7,SURFACE.shop,Math.max(1,Math.round(length/2))/4,.25);
    wallFace(facadeBase,top,wall,style,bays/4,levelCount/4);
    if (detail && !house && length>4) {
      const nx=(bz-az)/length, nz=(ax-bx)/length;
      const cornice=(y,width,depth,color)=>batch.face([
        [ax+nx*depth,y,az+nz*depth],[ax+nx*depth,y+width,az+nz*depth],
        [bx+nx*depth,y+width,bz+nz*depth],[bx+nx*depth,y,bz+nz*depth]
      ],color);
      cornice(top-.36,.48,.08,bigPink?0xd2b3ac:0xc2b9a6);
      if (facadeBase>root+2) {
        cornice(facadeBase-.16,.3,.1,0xc5bdaf);
        if (h<32 && seed>.44 && length>9 && i%3===0) {
          const color=[0x52706c,0x785345,0x7d5e47,0x526a71][i%4];
          const trim=Math.min(1,2/length);
          const sx=ax+(bx-ax)*trim,sz=az+(bz-az)*trim;
          const ex=bx+(ax-bx)*trim,ez=bz+(az-bz)*trim;
          batch.face([[sx,base+3.2,sz],[ex,base+3.2,ez],[ex+nx,base+2.85,ez+nz],[sx+nx,base+2.85,sz+nz]],color);
        }
      }
    }
  }
  const holes=(b.holes||[]).map(ring => {
    const last=ring.at(-1);
    return last && ring[0][0]===last[0] && ring[0][1]===last[1] ? ring.slice(0,-1) : ring;
  }).filter(ring=>ring.length>2);
  const contour=p.map(([x,z])=>new THREE.Vector2(x,z));
  const triangles=THREE.ShapeUtils.triangulateShape(contour,holes.map(r=>r.map(([x,z])=>new THREE.Vector2(x,z))));
  const all=p.concat(...holes);
  for(const [ia,ib,ic] of triangles) {
    const a=all[ia], b=all[ib], c=all[ic];
    batch.face([[c[0],top,c[1]],[b[0],top,b[1]],[a[0],top,a[1]]],roof,SURFACE.roof);
  }
  if(!detail) return;
  if (house && p.length===4) {
    const span=(a,b)=>Math.hypot(p[a][0]-p[b][0],p[a][1]-p[b][1]);
    const k=span(0,1)<span(1,2)?0:1;
    const ends=[k,(k+2)%4].map(i=>[(p[i][0]+p[(i+1)%4][0])/2,top+Math.min(3,span(i,(i+1)%4)*.28),(p[i][1]+p[(i+1)%4][1])/2]);
    const corners=p.map(([x,z])=>[x,top,z]);
    const a=corners[k],b=corners[(k+1)%4],c=corners[(k+2)%4],d=corners[(k+3)%4];
    batch.face([a,d,ends[1],ends[0]],roof);batch.face([b,ends[0],ends[1],c],roof);
    batch.face([a,ends[0],b],wall);batch.face([c,ends[1],d],wall);
  } else if(area>180 && inRing(x,z,p) && !holes.some(r=>inRing(x,z,r))){
    const length=Math.min(5,Math.max(1.6,Math.sqrt(area)*.097));
    const yaw=Math.atan2(p[1][1]-p[0][1],p[1][0]-p[0][0]);
    batch.box(x,top+.01,z,length,Math.min(2.4,length*.44),length*.76,0xa6a7a0,yaw);
    batch.box(x,top+Math.min(2.4,length*.44)+.02,z,length*.76,.12,length*.51,0x737c79,yaw);
    if (area>600) {
      const shift=length*2.1, nx=x+Math.cos(yaw)*shift,nz=z+Math.sin(yaw)*shift;
      if(inRing(nx,nz,p)) batch.box(nx,top+.01,nz,length*.76,1.1,length*.55,0xc1bfb2,yaw);
    }
  }
}
