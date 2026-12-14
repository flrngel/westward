import {hasDeckSurface, pavementHeight, railSpans, sectionPoint, BRIDGE_RAIL_OFFSET, roadTileCount, tunnelWallBases, TUNNEL_CLEARANCE} from './road-profile.js';
import {vehicleProfiles} from './vehicle-contact.js';
import {project} from './road-utils.js';

export const RIVER_LEVEL=4.25;
const cell=(x,z)=>Math.floor(x/80)+','+Math.floor(z/80);
function inRing(x,z,points){
  let inside=false;
  for(let i=0,j=points.length-1;i<points.length;j=i++){
    const [ax,az]=points[i],[bx,bz]=points[j];
    if((az>z)!==(bz>z)&&x<(bx-ax)*(z-az)/(bz-az)+ax)inside=!inside;
  }
  return inside;
}
function contains(p,x,z){
  return inRing(x,z,p.p)&&!p.holes?.some(h=>inRing(x,z,h));
}
export function railGap(gaps,x,y,z){
  return gaps.some(g=>Math.abs(g.y-y)<2&&Math.hypot(g.x-x,g.z-z)<3.5);
}

const railCache=new WeakMap();
function bridgeRails(road,segment,height){
  if(railCache.has(segment))return railCache.get(segment);
  const rails=[];
  for(const side of [-1,1])for(const [low,high] of railSpans(road,segment,side,height)){
    const offset=side*(segment.base.half+BRIDGE_RAIL_OFFSET);
    for(let i=1;i<segment.cuts.length;i++){
      const from=Math.max(segment.cuts[i-1],low/segment.length),to=Math.min(segment.cuts[i],high/segment.length);
      if(to<=from)continue;
      const [x,z]=sectionPoint(segment,from,offset),[endX,endZ]=sectionPoint(segment,to,offset);
      const length=Math.hypot(endX-x,endZ-z);
      if(!length)continue;
      const tx=(endX-x)/length,tz=(endZ-z)/length;
      // Select the outward face even on reversed ways and tapered deck ends.
      const sign=Math.sign((tz*segment.nx-tx*segment.nz)*side)||1;
      rails.push({x,z,length,tx,tz,nx:tz*sign,nz:-tx*sign});
    }
  }
  railCache.set(segment,rails);return rails;
}

// Clip the car footprint to the finite railing span. This includes the doors
// and trailing corners when the driver changes gear alongside the barrier.
function railOverlap(pose,rail){
  const {tx,tz,nx,nz,length}=rail;
  const dx=pose.x-rail.x,dz=pose.z-rail.z;
  const along=dx*tx+dz*tz,out=dx*nx+dz*nz;
  const halfLength=vehicleProfiles.ego.length/2,halfWidth=vehicleProfiles.ego.width/2;
  const reach=Math.hypot(halfLength,halfWidth)+.08;
  if(along< -reach||along>length+reach||Math.abs(out)>reach)return null;
  const ux=Math.sin(pose.yaw),uz=Math.cos(pose.yaw);
  const fa=(ux*tx+uz*tz)*halfLength,fo=(ux*nx+uz*nz)*halfLength;
  const sa=(uz*tx-ux*tz)*halfWidth,so=(uz*nx-ux*nz)*halfWidth;
  const radius=Math.abs(fo)+Math.abs(so);
  if(out+radius<-.08||out-radius>.08)return null;
  const corners=[[along+fa+sa,out+fo+so],[along+fa-sa,out+fo-so],
    [along-fa-sa,out-fo-so],[along-fa+sa,out-fo+so]];
  let deepest=-Infinity,at=along;
  function consider(a,n){if(n>deepest){deepest=n;at=a;}}
  for(let i=0;i<4;i++){
    const [a,n]=corners[i],[b,m]=corners[(i+1)%4];
    if(a>=0&&a<=length)consider(a,n);
    for(const end of [0,length]){
      if((a<end&&b>end)||(b<end&&a>end))consider(end,n+(m-n)*(end-a)/(b-a));
    }
  }
  return deepest>-.08?{depth:deepest+.08,at}:null;
}

export class DrivingSurfaces{
  constructor(data,city,net){
    this.city=city;this.net=net;this.buildings=new Map();this.localKey=null;
    this.tunnelSegments=new WeakMap();
    for(const b of data.buildings){
      let left=Infinity,top=Infinity,right=-Infinity,bottom=-Infinity;
      for(const [x,z] of b.p){left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,z);bottom=Math.max(bottom,z);}
      const footprint={shape:b,left,right,top,bottom};
      for(let x=Math.floor(left/80);x<=right/80;x++)for(let z=Math.floor(top/80);z<=bottom/80;z++){
        const k=x+','+z;if(!this.buildings.has(k))this.buildings.set(k,[]);this.buildings.get(k).push(footprint);
      }
    }
    this.water=data.areas.filter(a=>a.kind==='water').map(area=>{
      const xs=area.p.map(p=>p[0]),zs=area.p.map(p=>p[1]);
      return {area,left:Math.min(...xs),right:Math.max(...xs),top:Math.min(...zs),bottom:Math.max(...zs)};
    });
    this.bounds=data.terrain;
  }
  inBounds(x,z){
    const g=this.bounds;
    return !g||(x>=g.x&&z>=g.z&&x<=g.x+(g.w-1)*g.step&&z<=g.z+(g.h-1)*g.step);
  }
  waterAt(x,z){
    for(const {area,left,right,top,bottom} of this.water){
      if(x<left||x>right||z<top||z>bottom||!contains(area,x,z))continue;
      return {kind:'water',y:area.name==='Willamette River'?RIVER_LEVEL:this.city.elevation(x,z),name:area.name||'Water'};
    }
    return null;
  }
  buildingAt(x,y,z){
    return this.buildings.get(cell(x,z))?.some(({shape:b})=>{
      if(!contains(b,x,z))return false;
      const base=this.city.elevation(x,z);
      return y+1.4>base && y<base+Math.max(2,b.h||7);
    });
  }
  buildingContact(previous,next){
    const {x,z}=next,radius=vehicleProfiles.ego.width/2;
    const axle=vehicleProfiles.ego.length/2-radius,reach=axle+radius;
    const gap=(pose,b)=>{
      // Overlapping discs cover both bumpers and the cabin, including reverse.
      const ux=Math.sin(pose.yaw),uz=Math.cos(pose.yaw);
      let minimum=Infinity;
      for(const offset of [-axle,0,axle]){
        const px=pose.x+ux*offset,pz=pose.z+uz*offset;
        let d2=Infinity;
        for(const ring of [b.p,...(b.holes||[])]){
          for(let i=0,j=ring.length-1;i<ring.length;j=i++){
            const [ax,az]=ring[j],[bx,bz]=ring[i],dx=bx-ax,dz=bz-az;
            const t=Math.max(0,Math.min(1,((px-ax)*dx+(pz-az)*dz)/(dx*dx+dz*dz||1)));
            d2=Math.min(d2,(px-ax-dx*t)**2+(pz-az-dz*t)**2);
          }
        }
        const d=Math.sqrt(d2);
        minimum=Math.min(minimum,(contains(b,px,pz)?-d:d)-radius);
      }
      return minimum;
    };
    for(let i=Math.floor((x-reach)/80);i<=Math.floor((x+reach)/80);i++){
      for(let j=Math.floor((z-reach)/80);j<=Math.floor((z+reach)/80);j++){
        for(const b of this.buildings.get(i+','+j)||[]){
          if(x<b.left-reach||x>b.right+reach||z<b.top-reach||z>b.bottom+reach)continue;
          const base=this.city.elevation(x,z);
          const y=previous?.y??next.y;
          if(y+1.4<=base||y>=base+Math.max(2,b.shape.h||7))continue;
          const after=gap(next,b.shape);
          if(after<0&&(!previous||after<gap(previous,b.shape)-1e-8))return true;
        }
      }
    }
    return false;
  }
  roadsNear(x,z){
    const key=Math.floor(x/120)+','+Math.floor(z/120);
    if(key!==this.localKey){
      this.localKey=key;this.edges=this.net.nearby(x,z);
      this.bridgeEdges=this.edges.filter(e=>e.road.bridge&&(e.forward||e.road.oneway===-1));
      this.tunnelEdges=this.edges.filter(e=>e.road.tunnel&&(e.forward||e.road.oneway===-1));
    }
    return this.edges;
  }
  tunnelWallContact(previous,next){
    this.roadsNear(next.x,next.z);
    for(const edge of this.tunnelEdges){
      let walls=this.tunnelSegments.get(edge.segment);
      if(!walls){
        walls=[];
        const n=roadTileCount(edge.length);
        for(let i=0;i<n;i++){
          for(const [a,b] of tunnelWallBases(edge.road,edge.segment,i/n,(i+1)/n,this.city.roadElevation)){
            const length=Math.hypot(b[0]-a[0],b[2]-a[2]);
            if(length<.01)continue;
            const tx=(b[0]-a[0])/length,tz=(b[2]-a[2])/length;
            walls.push({x:a[0],z:a[2],y:a[1],grade:(b[1]-a[1])/length,length,tx,tz,nx:tz,nz:-tx});
          }
        }
        this.tunnelSegments.set(edge.segment,walls);
      }
      for(const wall of walls){
        const side=(previous.x-wall.x)*wall.nx+(previous.z-wall.z)*wall.nz;
        const face=side<=0?wall:{...wall,nx:-wall.nx,nz:-wall.nz};
        const hit=railOverlap(next,face);
        if(!hit)continue;
        const floor=wall.y+wall.grade*hit.at,y=next.y??previous.y;
        if(y>=floor+TUNNEL_CLEARANCE||y+1.48<=floor)continue;
        const before=railOverlap(previous,face);
        if(!before||hit.depth>before.depth+1e-7)return true;
      }
    }
    return false;
  }
  // A bridge or tunnel is eligible only when the car can meet it from its
  // current height. During a fall this also considers lower, stacked decks.
  support(x,z,ceiling,yaw,preferred,airborne=false){
    let best=null,score=Infinity;
    const consider=edge=>{
      const h=pavementHeight(edge,x,z,this.city.roadElevation);
      if(h===null||h>ceiling || (airborne&&edge.road.tunnel))return;
      const p=project(edge,x,z);
      const priority=(ceiling-h)*8+p.dist*.12+(1-Math.cos(edge.yaw-yaw))*.8;
      if(priority<score){best={kind:'road',edge,t:p.t,y:h};score=priority;}
    };
    consider(preferred);
    if(!best||best.t===0||best.t===1||Math.cos(preferred.yaw-yaw)<.5||airborne){
      for(const edge of this.roadsNear(x,z))if(edge!==preferred)consider(edge);
    }
    if(best&&!airborne&&(best.y>=ceiling-1.6||(preferred.road.tunnel&&best.edge.road.tunnel)))return best;
    const ground=this.waterAt(x,z)||{kind:'offroad',y:this.city.elevation(x,z)};
    return best&&best.y>=ground.y?best:ground;
  }
  groundSupport(car,next){
    const {x,z,yaw}=next,ceiling=car.y+1,previous=car.edge;
    const center=this.support(x,z,ceiling,yaw,previous);
    if(car.motion!=='road'||(center.kind==='road'&&car.y-center.y<=.55))return center;
    if(!previous.road.bridge&&car.y-center.y<=.55)return center;
    // A centre point can be over a joint while all four tyres still carry the
    // car. Require diagonal contacts on the same deck to carry its centre.
    const ux=Math.sin(yaw),uz=Math.cos(yaw),{axles,width}=vehicleProfiles.ego;
    const contacts=axles.map(axle=>[-1,1].map(side=>{
      const offset=side*(width/2-.055);
      const hit=this.support(x+axle*ux+offset*uz,z+axle*uz-offset*ux,ceiling,yaw,previous);
      const edge=hit.edge;
      if(!edge||Math.abs(hit.y-car.y)>.7)return null;
      return edge.a===previous.a||edge.a===previous.b||edge.b===previous.a||edge.b===previous.b?hit:null;
    }));
    for(const side of [0,1]){
      const rear=contacts[0][side],front=contacts[1][1-side];
      if(!rear||!front)continue;
      const edge=front.edge,y=rear.y+(front.y-rear.y)*(-axles[0])/(axles[1]-axles[0]);
      return {kind:'road',edge,t:project(edge,x,z).t,y};
    }
    return center;
  }
  fitVehicle(car,kind){
    const profile=vehicleProfiles[kind];
    if(!profile)return;
    const {x,z,yaw,edge}=car,onRoad=car.motion!=='offroad';
    const forwardX=Math.sin(yaw),forwardZ=Math.cos(yaw);
    const [rear,front]=profile.axles,track=profile.width-.11;
    const roadHeight=this.city.roadElevation;
    const wheel=(axle,side)=>{
      const lateral=side*track/2;
      const px=x+forwardX*axle+forwardZ*lateral,pz=z+forwardZ*axle-forwardX*lateral;
      if(!onRoad)return this.city.elevation(px,pz);
      const h=pavementHeight(edge,px,pz,roadHeight);
      if(h!==null)return h;
      // An axle can already be on the next piece while the vehicle centre is
      // still on this one. Only connected pavement at this level can carry it.
      let nearest=null;
      for(const node of [edge.a,edge.b]){
        if(Math.hypot(node.x-px,node.z-pz)>edge.segment.base.half+profile.length)continue;
        for(const next of [...node.in,...node.out]){
          if(next.segment===edge.segment)continue;
          const y=pavementHeight(next,px,pz,roadHeight);
          if(y!==null&&Math.abs(y-car.y)<1.4&&(nearest===null||Math.abs(y-car.y)<Math.abs(nearest-car.y)))nearest=y;
        }
      }
      if(nearest!==null)return nearest;
      if(!hasDeckSurface(edge.road)&&!edge.road.tunnel)return this.city.elevation(px,pz);
      // A tyre hanging off an elevated deck exerts no ground constraint.
      return null;
    };
    let rr=wheel(rear,-1),rl=wheel(rear,1),fr=wheel(front,-1),fl=wheel(front,1);
    const contacts=Number(rr!==null)+Number(rl!==null)+Number(fr!==null)+Number(fl!==null);
    if(contacts<3)return;
    if(rr===null)rr=rl+fr-fl;
    else if(rl===null)rl=rr+fl-fr;
    else if(fr===null)fr=fl+rr-rl;
    else if(fl===null)fl=fr+rl-rr;
    const rearY=(rr+rl)/2,frontY=(fr+fl)/2,grade=(frontY-rearY)/(front-rear);
    // Local +Z is forward and +X is driver-left. Fit the four tyre heights
    // in the same YXZ rotation order used by the chassis and its camera rig.
    car.pitch=-Math.atan(grade);
    car.roll=Math.atan(Math.cos(car.pitch)*(rl-rr+fl-fr)/(2*track));
    car.y=rearY-grade*rear;
  }
  railContact(car,next,gaps,dt){
    let best=null;
    this.roadsNear(next.x,next.z);
    for(const edge of this.bridgeEdges){
      const s=edge.segment;
      if(project(edge,next.x,next.z).dist>s.base.half+5)continue;
      if(Math.abs(this.city.roadElevation(edge.road,next.x,next.z,s.index)-car.y)>1.5)continue;
      for(const rail of bridgeRails(edge.road,s,this.city.roadElevation)){
        const hit=railOverlap(next,rail);
        if(!hit||hit.depth<=(best?.depth??0))continue;
        const x=rail.x+rail.tx*hit.at,z=rail.z+rail.tz*hit.at;
        if(railGap(gaps,x,car.y,z))continue;
        // Pre-existing penetration is position error, never impact velocity.
        const old=railOverlap(car,rail);
        const dx=next.x-car.x,dz=next.z-car.z;
        const normalSpeed=old?Math.max(0,hit.depth-old.depth)/dt:Math.max(0,dx*rail.nx+dz*rail.nz)/dt;
        best={x,y:car.y,z,nx:rail.nx,nz:rail.nz,depth:hit.depth,normalSpeed};
      }
    }
    return best;
  }
}
