import {BufferAttribute} from 'three';
import {roadPavement,roadTileCount,tunnelWallBases,TUNNEL_CLEARANCE} from './road-profile.js';

export function tunnelOpenings(roads,height){
  const openings=[];
  const strips=[];
  for(const road of roads){
    for(const segment of road.segments||[]){
      if(!segment)continue;
      if(height.cutApproaches?.has(segment)){
        for(const rows of roadPavement(road,segment,height).tiles){
          for(let i=1;i<rows.length;i++){
            const [a,d]=rows[i-1],[b,c]=rows[i];
            strips.push([a,b,c,d]);
          }
        }
      }
      if(!road.tunnel)continue;
      const count=roadTileCount(segment.length);
      for(let i=0;i<count;i++){
        const [[a,b],[d,c]]=tunnelWallBases(road,segment,i/count,(i+1)/count,height);
        strips.push([a,b,c,d]);
      }
    }
  }
  for(const [a,b,c,d] of strips){
    // Use the same two roof triangles as the visible shell, including
    // skewed joints. A terrain sample above the roof stays on the hillside.
    for(const corners of [[a,b,c],[c,d,a]]){
      const [p,q,r]=corners;
      const dx=q[0]-p[0],dz=q[2]-p[2],ex=r[0]-p[0],ez=r[2]-p[2];
      const det=dx*ez-dz*ex;
      if(Math.abs(det)<1e-6)continue;
      const gx=((q[1]-p[1])*ez-(r[1]-p[1])*dz)/det;
      const gz=(dx*(r[1]-p[1])-ex*(q[1]-p[1]))/det;
      const planes=corners.map((a,j)=>{
        const b=corners[(j+1)%3];
        return v=>Math.sign(det)*((b[0]-a[0])*(v[2]-a[2])-(b[2]-a[2])*(v[0]-a[0]));
      });
      planes.push(v=>p[1]+gx*(v[0]-p[0])+gz*(v[2]-p[2])+TUNNEL_CLEARANCE+.02-v[1]);
      openings.push({corners,planes});
    }
  }
  return openings;
}

// Retain the portion outside the tunnel. Interpolate normals and imagery UVs
// at every cut so the surrounding terrain keeps its original appearance.
function subtract(poly,planes){
  if(planes.some(side=>poly.every(v=>side(v)<=0)))return [poly];
  const result=[];
  let inside=poly;
  for(const side of planes){
    const keep=[],clip=[];
    let a=inside.at(-1),da=side(a);
    for(const b of inside){
      const db=side(b);
      if((da<0&&db>0)||(da>0&&db<0)){
        const t=da/(da-db),p=a.map((value,k)=>value+(b[k]-value)*t);
        keep.push(p);clip.push(p);
      }
      if(db<=0)keep.push(b);
      if(db>=0)clip.push(b);
      a=b;da=db;
    }
    if(clip.length<3)return [poly];
    if(keep.length>=3)result.push(keep);
    inside=clip;
  }
  return result;
}

export function cutTunnelTerrain(geometry,grid,openings){
  const {x,z,w,h,step}=grid, cells=new Map();
  for(const {corners,planes} of openings){
    const xs=corners.map(p=>(p[0]-x)/step),zs=corners.map(p=>(p[2]-z)/step);
    for(let j=Math.max(0,Math.floor(Math.min(...zs)));j<=Math.min(h-2,Math.floor(Math.max(...zs)));j++){
      for(let i=Math.max(0,Math.floor(Math.min(...xs)));i<=Math.min(w-2,Math.floor(Math.max(...xs)));i++){
        const key=j*w+i;
        if(!cells.has(key))cells.set(key,[]);
        cells.get(key).push(planes);
      }
    }
  }
  if(!cells.size)return;
  const {position,normal,uv}=geometry.attributes,original=geometry.index.array;
  const index=[],extra=[],vertexIds=new Map();
  function vertex(i){
    const v=[position.getX(i),position.getY(i),position.getZ(i),normal.getX(i),normal.getY(i),normal.getZ(i),uv.getX(i),uv.getY(i)];
    vertexIds.set(v,i);return v;
  }
  function id(v){
    if(!vertexIds.has(v)){vertexIds.set(v,position.count+extra.length);extra.push(v);}
    return vertexIds.get(v);
  }
  for(let n=0;n<original.length;n+=3){
    const a=original[n],b=original[n+1],c=original[n+2];
    const cell=Math.min(a%w,b%w,c%w)+w*Math.floor(Math.min(a,b,c)/w);
    const cuts=cells.get(cell);
    if(!cuts){index.push(a,b,c);continue;}
    let parts=[[vertex(a),vertex(b),vertex(c)]];
    for(const planes of cuts)parts=parts.flatMap(poly=>subtract(poly,planes));
    for(const part of parts)for(let k=1;k<part.length-1;k++)index.push(id(part[0]),id(part[k]),id(part[k+1]));
  }
  for(const [name,attr,offset] of [['position',position,0],['normal',normal,3],['uv',uv,6]]){
    const size=attr.itemSize,values=new Float32Array((attr.count+extra.length)*size);
    values.set(attr.array);
    for(let n=0;n<extra.length;n++)for(let k=0;k<size;k++)values[(attr.count+n)*size+k]=extra[n][offset+k];
    geometry.setAttribute(name,new BufferAttribute(values,size));
  }
  geometry.setIndex(index);
}
