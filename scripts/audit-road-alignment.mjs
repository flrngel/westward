// Stream the same tile faces as the browser; retain only one segment at a time.
import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {Network} from '../src/network.js';
import {createRoadHeights,addRoad} from '../src/city-roads.js';
import {terrainElevation} from '../src/terrain-profile.js';
import {pavementHeight,roadTileCount,sectionPoint} from '../src/road-profile.js';
import {SURFACE} from '../src/city-surfaces.js';

const data=JSON.parse(gunzipSync(readFileSync(new URL('../public/data/portland.json.gz',import.meta.url))));
const net=new Network(data),elevation=terrainElevation(data.terrain),roadHeight=createRoadHeights(data.roads,elevation);
const ctx={elevation,roadHeight};
const stats={roadWays:data.roads.length,directedEdges:net.edges.length,segments:0,linkedEnds:0,
  asphaltTriangles:0,paintTriangles:0,unsupportedSamples:0,paintBelowAsphalt:0,asphaltBelowTerrain:0,
  maxThroughCurbGapM:0,maxAsphaltContactErrorM:0,minPaintClearanceM:Infinity};
let firstFailure;
const seen=new Set(),pairs=new Set();
function fail(edge,reason){firstFailure??={reason,wayId:edge.road.wayId,nodeId:edge.a.id};}
for(const edge of net.edges){
  const {segment,road}=edge;
  if(seen.has(segment))continue;
  seen.add(segment);stats.segments++;
  for(const [end,other] of segment.next.entries()){
    if(!other||pairs.has(other.s))continue;
    stats.linkedEnds++;
    const sign=end===other.end?-1:1;
    for(const side of [-1,1]){
      const a=sectionPoint(segment,end,side*segment.base.half),b=sectionPoint(other.s,other.end,side*sign*other.s.base.half);
      stats.maxThroughCurbGapM=Math.max(stats.maxThroughCurbGapM,Math.hypot(a[0]-b[0],a[1]-b[1]));
    }
  }
  pairs.add(segment);
  const asphaltFaces=[],overlaps=[];
  const batch={box(){},face(vertices,color,surface){
    const asphalt=surface===SURFACE.asphalt;
    const paint=[0xeac369,0xf3eee2,0xf5f2e7,0xe0ded1,0xe6dfc9].includes(color);
    if(!asphalt&&!paint)return;
    for(let i=1;i<vertices.length-1;i++){
      const [a,b,c]=[vertices[0],vertices[i],vertices[i+1]];
      const area=(b[0]-a[0])*(c[2]-a[2])-(c[0]-a[0])*(b[2]-a[2]);
      if(Math.abs(area)<1e-8)continue;
      const x=(a[0]+b[0]+c[0])/3,y=(a[1]+b[1]+c[1])/3,z=(a[2]+b[2]+c[2])/3;
      const contact=pavementHeight(edge,x,z,roadHeight);
      if(asphalt){stats.asphaltTriangles++;asphaltFaces.push([a,b,c]);}else stats.paintTriangles++;
      if(contact===null){stats.unsupportedSamples++;fail(edge,'missing pavement');continue;}
      if(asphalt){
        if(contact>y+1e-5)overlaps.push({x,z,contact,y});
        else stats.maxAsphaltContactErrorM=Math.max(stats.maxAsphaltContactErrorM,Math.abs(contact-y));
        if(!road.tunnel&&y<elevation(x,z)-1e-5){stats.asphaltBelowTerrain++;fail(edge,'buried road');}
      }else{
        stats.minPaintClearanceM=Math.min(stats.minPaintClearanceM,y-contact);
        if(y<contact-.002){stats.paintBelowAsphalt++;fail(edge,'buried paint');}
      }
    }
  }};
  const tiles=roadTileCount(segment.length);
  for(let j=0;j<tiles;j++)addRoad(batch,{road,i:segment.index,from:j/tiles,to:(j+1)/tiles},ctx,true);
  for(const {x,z,contact,y} of overlaps){
    // Independently find the highest rendered face of an overlapping bridge fork.
    let visible=y;
    for(const [a,b,c] of asphaltFaces){
      const bx=b[0]-a[0],bz=b[2]-a[2],cx=c[0]-a[0],cz=c[2]-a[2],det=bx*cz-bz*cx;
      const dx=x-a[0],dz=z-a[2],u=(dx*cz-dz*cx)/det,v=(bx*dz-bz*dx)/det;
      if(u>=-1e-7&&v>=-1e-7&&u+v<=1+1e-7)
        visible=Math.max(visible,a[1]+u*(b[1]-a[1])+v*(c[1]-a[1]));
    }
    stats.maxAsphaltContactErrorM=Math.max(stats.maxAsphaltContactErrorM,Math.abs(visible-contact));
  }
}
console.log(JSON.stringify({...stats,firstFailure},null,2));
if(firstFailure||stats.maxThroughCurbGapM>.02||stats.maxAsphaltContactErrorM>.03)process.exitCode=1;
