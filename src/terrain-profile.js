// The indexed terrain mesh splits each raster cell from NE to SW.
function sampleGrid(grid) {
  const {x,z,w,h,step,values}=grid;
  function at(px,pz){
    const gx=Math.max(0,Math.min(w-1,(px-x)/step)),gz=Math.max(0,Math.min(h-1,(pz-z)/step));
    const i=Math.min(w-2,Math.floor(gx)),j=Math.min(h-2,Math.floor(gz)),u=gx-i,v=gz-j;
    const a=values[j*w+i],b=values[j*w+i+1],c=values[(j+1)*w+i],d=values[(j+1)*w+i+1];
    return u+v<=1?a+(b-a)*u+(c-a)*v:d+(c-d)*(1-u)+(b-d)*(1-v);
  }
  at.grid=grid;
  return at;
}

export function terrainElevation(grid){
  const coarse=sampleGrid(grid);
  if(!grid.patches?.length)return coarse;
  const origins=new Set(grid.patches.filter(p=>p.group).map(p=>[p.group,p.x,p.z].join(',')));
  const patches=grid.patches.map(p=>{
    const right=p.x+(p.w-1)*p.step,bottom=p.z+(p.h-1)*p.step;
    // At internal tile boundaries both sides use the same USGS samples.
    // Feather only where the fine grid meets the regional DEM, including corners.
    const missing=[];
    if(p.group)for(let dx=-1;dx<=1;dx++)for(let dz=-1;dz<=1;dz++){
      if(!origins.has([p.group,p.x+dx*(right-p.x),p.z+dz*(bottom-p.z)].join(',')))missing.push([dx,dz]);
    }
    const values=p.values.map((v,i)=>{
      const x=p.x+(i%p.w)*p.step,z=p.z+Math.floor(i/p.w)*p.step;
      let distance=32;
      if(p.group){
        for(const [dx,dz] of missing)distance=Math.min(distance,Math.hypot(dx<0?x-p.x:dx>0?right-x:0,dz<0?z-p.z:dz>0?bottom-z:0));
      }else distance=Math.min(x-p.x,right-x,z-p.z,bottom-z);
      const weight=Math.min(1,distance/32);
      return v*weight+coarse(x,z)*(1-weight);
    });
    return {...p,values,right,bottom};
  });
  const cells=new Map(),cellSize=320;
  const key=(x,z)=>Math.floor(x/cellSize)*65536+Math.floor(z/cellSize);
  for(const p of patches){
    const sample=sampleGrid(p);
    for(let x=Math.floor(p.x/cellSize);x<=Math.floor(p.right/cellSize);x++)
      for(let z=Math.floor(p.z/cellSize);z<=Math.floor(p.bottom/cellSize);z++){
        const k=x*65536+z;
        if(!cells.has(k))cells.set(k,[]);
        cells.get(k).push({p,sample});
      }
  }
  function at(x,z){
    const bucket=cells.get(key(x,z));
    if(bucket)for(const {p,sample} of bucket)
      if(x>=p.x&&x<=p.right&&z>=p.z&&z<=p.bottom)return sample(x,z);
    return coarse(x,z);
  }
  at.grid={...grid,patches};return at;
}

function split(polygon,signed,intersection){
  const low=[],high=[];
  let a=polygon.at(-1),da=signed(a);
  for(const b of polygon){
    const db=signed(b);
    if((da>1e-9&&db< -1e-9)||(da< -1e-9&&db>1e-9)){
      const p=intersection(a,b,da/(da-db));low.push(p);high.push(p);
    }
    if(db<=1e-9)low.push(b);
    if(db>=-1e-9)high.push(b);
    a=b;da=db;
  }
  return [low,high].filter(p=>p.length>=3);
}
const interpolate=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t);

// Clip only faces that cross a DEM triangle boundary. Coplanar pieces align
// with the terrain under every pixel. No extra road geometry is held offscreen.
// An elevated deck preserves its grade where that clears the coarse DEM.
export function drapeFace(batch,verts,grid,height,lift,color,surface,elevated=false){
  if(!grid){batch.face(verts,color,surface);return;}
  for(const p of grid.patches||[]){
    if(verts.every(v=>v[0]<p.x)||verts.every(v=>v[0]>p.right)||
       verts.every(v=>v[2]<p.z)||verts.every(v=>v[2]>p.bottom))continue;
    // The finer grid subdivides whole parent cells with the same diagonal.
    grid=p;break;
  }
  const cuts=[];
  const axes=[p=>p[0],p=>p[2],p=>p[0]+p[2]],offsets=[grid.x,grid.z,grid.x+grid.z];
  for(let axis=0;axis<3;axis++){
    const value=axes[axis],offset=offsets[axis];
    const vals=verts.map(value),low=Math.min(...vals),high=Math.max(...vals);
    for(let at=offset+grid.step*(1+Math.floor((low-offset+1e-8)/grid.step));at<high-1e-8;at+=grid.step)
      cuts.push(p=>value(p)-at);
  }
  const clearance=p=>p[1]-height(p[0],p[2])-lift;
  if(!cuts.length&&(!elevated||verts.every(p=>clearance(p)>=-1e-9))){batch.face(verts,color,surface);return;}
  // Start with the original diagonal; a strongly tapered quad can be concave.
  let pieces=verts.length===3?[verts]:[[verts[0],verts[1],verts[2]],[verts[2],verts[3],verts[0]]];
  const intersection=(a,b,t)=>{
    const p=interpolate(a,b,t);
    if(!elevated)p[1]=height(p[0],p[2])+lift;
    return p;
  };
  for(const cut of cuts)pieces=pieces.flatMap(poly=>split(poly,cut,intersection));
  if(elevated){
    pieces=pieces.flatMap(poly=>{
      const ds=poly.map(clearance);
      if(Math.min(...ds)>=-1e-9)return [poly];
      const parts=Math.max(...ds)<=1e-9?[poly]:split(poly,clearance,interpolate);
      return parts.map(part=>part.map(p=>[p[0],Math.max(p[1],height(p[0],p[2])+lift),p[2]]));
    });
  }
  for(const polygon of pieces){
    for(let i=1;i<polygon.length-1;i++)batch.face([polygon[0],polygon[i],polygon[i+1]],color,surface);
  }
}

// Deck triangles can be skewed at bridge splits. Clip paint against the
// actual deck in plan view before lifting it, including its terrain envelope.
export function deckRibbon(batch,verts,rows,grid,floor,lift,color,surface){
  const bx=verts.map(p=>p[0]),bz=verts.map(p=>p[2]);
  const minX=Math.min(...bx),maxX=Math.max(...bx),minZ=Math.min(...bz),maxZ=Math.max(...bz);
  for(let i=1;i<rows.length;i++){
    const [a,b]=rows[i-1],[d,c]=rows[i];
    for(const face of [[a,b,c],[a,c,d]]){
      if(face.every(p=>p[0]<minX)||face.every(p=>p[0]>maxX)||face.every(p=>p[2]<minZ)||face.every(p=>p[2]>maxZ))continue;
      const [p,q,r]=face,dx=q[0]-p[0],dz=q[2]-p[2],ex=r[0]-p[0],ez=r[2]-p[2],det=dx*ez-dz*ex;
      if(Math.abs(det)<1e-8)continue;
      let poly=verts;
      for(let j=0;j<3&&poly.length;j++){
        const p=face[j],q=face[(j+1)%3],ux=q[0]-p[0],uz=q[2]-p[2];
        const side=v=>Math.sign(det)*(ux*(v[2]-p[2])-uz*(v[0]-p[0]));
        const clipped=[];
        let prev=poly.at(-1),da=side(prev);
        for(const v of poly){
          const db=side(v);
          if((da<0)!==(db<0))clipped.push(interpolate(prev,v,da/(da-db)));
          if(db>=0)clipped.push(v);
          prev=v;da=db;
        }
        poly=clipped;
      }
      if(poly.length<3)continue;
      poly=poly.map(v=>{
        const x=v[0]-p[0],z=v[2]-p[2],u=(x*ez-z*ex)/det,w=(dx*z-dz*x)/det;
        return [v[0],p[1]+u*(q[1]-p[1])+w*(r[1]-p[1])+lift,v[2]];
      });
      for(let j=1;j<poly.length-1;j++)
        drapeFace(batch,[poly[0],poly[j],poly[j+1]],grid,floor,lift,color,surface,true);
    }
  }
}
