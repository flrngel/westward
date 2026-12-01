import * as THREE from 'three';
import {RIVER_LEVEL} from './driving-surfaces.js';
import {terrainElevation} from './terrain-profile.js';
import { roadWidth } from './road-utils.js';

export function createTerrain(data,imagery) {
  const grid = data.terrain;
  const extent = { x: Infinity, z: Infinity, maxX: -Infinity, maxZ: -Infinity };
  for (const road of data.roads) for (const [x,z] of road.p) {
    extent.x = Math.min(extent.x, x); extent.z = Math.min(extent.z, z);
    extent.maxX = Math.max(extent.maxX, x); extent.maxZ = Math.max(extent.maxZ, z);
  }
  const step = grid?.step || 55;
  const x0 = grid?.x ?? (extent.x - 250), z0 = grid?.z ?? (extent.z - 250);
  const w = grid?.w || Math.ceil((extent.maxX + 250 - x0) / step) + 1;
  const h = grid?.h || Math.ceil((extent.maxZ + 250 - z0) / step) + 1;
  const sizeX = (w - 1) * step, sizeZ = (h - 1) * step;
  const values = grid?.values;
  const val = (i,j) => values?.[j * w + i] || 0;

  // Match the exact triangle diagonal used to draw terrain. Vehicle contacts,
  // asphalt, pedestrians and the visible hill therefore use one height field.
  const elevation=terrainElevation(grid??{x:x0,z:z0,w,h,step,values:new Float32Array(w*h)});

  const canvas = document.createElement('canvas');
  canvas.width = 3072;
  canvas.height = Math.min(3072, Math.max(512, Math.round(3072*sizeZ/sizeX)));
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#a6a88f'; ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.scale(canvas.width/sizeX, canvas.height/sizeZ);
  ctx.translate(-x0,-z0);
  function path(ring) {
    if (!ring.length) return;
    ctx.moveTo(ring[0][0],ring[0][1]);
    for (let k=1;k<ring.length;k++) ctx.lineTo(ring[k][0],ring[k][1]);
    ctx.closePath();
  }
  for (const area of data.areas) {
    if (area.p.length < 3) continue;
    ctx.beginPath(); path(area.p);
    for (const ring of area.holes || []) path(ring);
    ctx.fillStyle = {water:'#68959a',park:'#7f995f',wood:'#537852',parking:'#8a8c86'}[area.kind] || '#93a17d';
    ctx.fill('evenodd');
    if (area.kind === 'water') {
      ctx.save(); ctx.clip('evenodd');
      const p = area.p;
      let left=Infinity, right=-Infinity, top=Infinity, bottom=-Infinity;
      for (const [x,z] of p) {
        left=Math.min(left,x); right=Math.max(right,x); top=Math.min(top,z); bottom=Math.max(bottom,z);
      }
      ctx.fillStyle = 'rgba(203,222,213,.23)';
      for (let z=top; z<bottom; z+=11) {
        const off = ((z*91.375)%71 + 71)%71;
        for (let x=left+off; x<right; x+=78) ctx.fillRect(x,z,7+off*.22,1.2);
      }
      ctx.restore();
    }
  }
  // Beyond the mesh streaming radius retain the real road network and rooftops
  // in the landscape, including the hills in the rear-view cameras.
  ctx.lineJoin='round'; ctx.lineCap='round';
  for (const road of data.roads) {
    if (road.tunnel || road.p.length<2) continue;
    const [p,...rest] = road.p;
    ctx.beginPath(); ctx.moveTo(p[0],p[1]);
    for (const [x,z] of rest) ctx.lineTo(x,z);
    ctx.strokeStyle='#777b78'; ctx.lineWidth=roadWidth(road); ctx.stroke();
  }
  ctx.fillStyle = '#b4b4a8';
  for (const b of data.buildings) {
    ctx.beginPath(); path(b.p); ctx.fill();
  }
  const river=data.areas.find(a=>a.kind==='water' && a.name==='Willamette River');
  let riverMesh=null, riverTexture=null, bankMesh=null;
  if(river) {
    // The coarse elevation raster straddles the waterline at the banks.
    // Cut the exact surveyed outline out of it and place a level river bed.
    ctx.globalCompositeOperation='destination-out';
    ctx.beginPath(); path(river.p); for(const hole of river.holes||[])path(hole);
    ctx.fill('evenodd');ctx.globalCompositeOperation='source-over';
    const clean=ring=>ring.length>1 && ring[0][0]===ring.at(-1)[0] && ring[0][1]===ring.at(-1)[1]?ring.slice(0,-1):ring;
    const outer=clean(river.p),holes=(river.holes||[]).map(clean);
    const tri=THREE.ShapeUtils.triangulateShape(outer.map(p=>new THREE.Vector2(...p)),holes.map(r=>r.map(p=>new THREE.Vector2(...p))));
    const points=outer.concat(...holes), coords=[], uvs=[];
    for(const [i,j,k] of tri) for(const n of [k,j,i]){
      const [x,z]=points[n];coords.push(x,RIVER_LEVEL,z);uvs.push(x/57,z/57);
    }
    const geometry=new THREE.BufferGeometry();
    geometry.setAttribute('position',new THREE.Float32BufferAttribute(coords,3));
    geometry.setAttribute('uv',new THREE.Float32BufferAttribute(uvs,2));
    geometry.computeVertexNormals();
    const normals=document.createElement('canvas');normals.width=normals.height=256;
    const waterCtx=normals.getContext('2d'),pixels=waterCtx.createImageData(256,256);
    const height=(x,y)=>{
      const ax=x*2*Math.PI/256,ay=y*2*Math.PI/256;
      return .6*Math.sin(ay*18+3*Math.sin(ax*2)+1.3*Math.cos(ay*3+ax))+
        .28*Math.sin(ay*37+2.4*Math.sin(ax*7-ay*2))+
        .16*Math.cos(ay*49+ax*5+2.3*Math.cos(ax*3+ay));
    };
    for(let y=0;y<256;y++)for(let x=0;x<256;x++){
      const off=(y*256+x)*4,dx=height(x+1,y)-height(x-1,y),dy=height(x,y+1)-height(x,y-1);
      const n=Math.hypot(dx,dy,1);
      pixels.data[off]=128-127*dx/n;pixels.data[off+1]=128-127*dy/n;
      pixels.data[off+2]=128+127/n;pixels.data[off+3]=255;
    }
    waterCtx.putImageData(pixels,0,0);
    riverTexture=new THREE.CanvasTexture(normals);riverTexture.wrapS=riverTexture.wrapT=THREE.RepeatWrapping;riverTexture.anisotropy=4;
    const waterMat=new THREE.MeshStandardMaterial({color:0x497e89,metalness:.12,roughness:.31,normalMap:riverTexture,normalScale:new THREE.Vector2(.21,.21)});
    riverMesh=new THREE.Mesh(geometry,waterMat);riverMesh.receiveShadow=true;
    const bank=[];
    for(const [ringIndex,ring] of [outer,...holes].entries()) {
      let signedArea=0;
      for(let i=0;i<ring.length;i++) {
        const a=ring[i],b=ring[(i+1)%ring.length];signedArea+=a[0]*b[1]-a[1]*b[0];
      }
      const side=(signedArea>=0?1:-1)*(ringIndex===0?1:-1);
      function bankTop(i){
        const a=ring[(i+ring.length-1)%ring.length],b=ring[i],c=ring[(i+1)%ring.length];
        const dx=c[0]-a[0],dz=c[1]-a[1],d=Math.hypot(dx,dz)||1;
        const x=b[0]+side*dz/d*3.8,z=b[1]-side*dx/d*3.8;
        return [x,Math.max(4.34,elevation(x,z)+.08),z];
      }
      for(let i=0;i<ring.length;i++){
        const j=(i+1)%ring.length,a=ring[i],b=ring[j];
        const ta=bankTop(i),tb=bankTop(j),ba=[a[0],4.0,a[1]],bb=[b[0],4.0,b[1]];
        bank.push(...ta,...tb,...bb,...bb,...ba,...ta);
      }
    }
    const bankGeo=new THREE.BufferGeometry();bankGeo.setAttribute('position',new THREE.Float32BufferAttribute(bank,3));bankGeo.computeVertexNormals();
    bankMesh=new THREE.Mesh(bankGeo,new THREE.MeshStandardMaterial({color:0x929286,roughness:.96,side:THREE.DoubleSide}));
    bankMesh.receiveShadow=true;
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace=THREE.SRGBColorSpace; tex.anisotropy=4;
  const geo = new THREE.PlaneGeometry(sizeX,sizeZ,w-1,h-1);
  geo.rotateX(-Math.PI/2);
  const pos=geo.getAttribute('position');
  for (let j=0;j<h;j++) for (let i=0;i<w;i++) {
    pos.setXYZ(j*w+i,x0+i*step,val(i,j),z0+j*step);
  }
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  const mat = new THREE.MeshStandardMaterial({map:tex,roughness:.96,alphaTest:.49});
  // At the two Burnside portals a single-valued terrain mesh otherwise spans
  // the opening between the asphalt and the roof. Keep the hill above it.
  const tunnel=data.roads.find(r=>r.wayId===32654068&&r.tunnel);
  mat.onBeforeCompile = shader => {
    imagery.shader(shader);
    if(tunnel){
      const [a,b]=[tunnel.p[0],tunnel.p.at(-1)];
      shader.uniforms.boreLine={value:new THREE.Vector4(...a,b[0]-a[0],b[1]-a[1])};
      shader.uniforms.boreProfile={value:new THREE.Vector3(elevation(...a)+.2,elevation(...b)+.2,roadWidth(tunnel)/2+.45)};
      shader.vertexShader='varying float groundLevel;\n'+shader.vertexShader.replace('#include <begin_vertex>',
        '#include <begin_vertex>\ngroundLevel=position.y;');
      shader.fragmentShader='varying float groundLevel; uniform vec4 boreLine; uniform vec3 boreProfile;\n'+shader.fragmentShader.replace('#include <alphatest_fragment>',`
        #include <alphatest_fragment>
        vec2 delta=vMapXZ-boreLine.xy;
        float along=dot(delta,boreLine.zw)/dot(boreLine.zw,boreLine.zw);
        if(along>=0. && along<=1. && length(delta-along*boreLine.zw)<boreProfile.z &&
           groundLevel<mix(boreProfile.x,boreProfile.y,along)+5.52)discard;`);
    }
    shader.fragmentShader=shader.fragmentShader.replace('#include <map_fragment>',
      '#include <map_fragment>\nif(orthoOn>.5)diffuseColor.rgb=mix(diffuseColor.rgb,orthoColor(),.88);');
  };
  const mesh = new THREE.Mesh(geo,mat);
  mesh.receiveShadow=true;
  const patches=elevation.grid.patches||[];
  if(patches.length){
    const retained=[],index=geo.index.array;
    for(let i=0;i<index.length;i+=3){
      const a=index[i],b=index[i+1],c=index[i+2];
      const x=(pos.getX(a)+pos.getX(b)+pos.getX(c))/3,z=(pos.getZ(a)+pos.getZ(b)+pos.getZ(c))/3;
      if(!patches.some(p=>x>=p.x&&x<=p.right&&z>=p.z&&z<=p.bottom))retained.push(a,b,c);
    }
    geo.setIndex(retained);
  }
  for(const patch of patches){
    const fine=new THREE.PlaneGeometry(patch.right-patch.x,patch.bottom-patch.z,patch.w-1,patch.h-1);
    fine.rotateX(-Math.PI/2);
    for(let j=0;j<patch.h;j++)for(let i=0;i<patch.w;i++){
      const k=j*patch.w+i,x=patch.x+i*patch.step,z=patch.z+j*patch.step;
      fine.attributes.position.setXYZ(k,x,patch.values[k],z);
      fine.attributes.uv.setXY(k,(x-x0)/sizeX,1-(z-z0)/sizeZ);
    }
    fine.computeVertexNormals();fine.computeBoundingSphere();
    const insert=new THREE.Mesh(fine,mat);insert.receiveShadow=true;mesh.add(insert);
  }
  if(riverMesh)mesh.add(riverMesh,bankMesh);
  return {mesh, elevation, dispose(){
    for(const child of mesh.children)if(child.material===mat)child.geometry.dispose();
    geo.dispose();mat.dispose();tex.dispose();riverTexture?.dispose();
    if(riverMesh){riverMesh.material.dispose();riverMesh.geometry.dispose();bankMesh.material.dispose();bankMesh.geometry.dispose();}
  }};
}
