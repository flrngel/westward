import {pavementHeight, railRange, sectionPoint, BRIDGE_RAIL_OFFSET} from './road-profile.js';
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

export class DrivingSurfaces{
  constructor(data,city,net){
    this.city=city;this.net=net;this.buildings=new Map();this.localKey=null;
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
          if(previous.y+1.4<=base||previous.y>=base+Math.max(2,b.shape.h||7))continue;
          const after=gap(next,b.shape);
          if(after<0&&after<gap(previous,b.shape)-1e-8)return true;
        }
      }
    }
    return false;
  }
  roadsNear(x,z){
    const key=Math.floor(x/120)+','+Math.floor(z/120);
    if(key!==this.localKey){this.localKey=key;this.edges=this.net.nearby(x,z);}
    return this.edges;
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
  // Sweep the bumper across actual rail segments, including tapered ends.
  railContact(e,x,z,yaw,gaps){
    if(!e.edge.road.bridge)return null;
    const sign=Math.sign(e.speed),ux=Math.sin(yaw),uz=Math.cos(yaw);
    const dx=x-e.x,dz=z-e.z;
    for(const edge of this.roadsNear(x,z)){
      if(!edge.road.bridge||(!edge.forward && edge.road.oneway!==-1))continue;
      const p=project(edge,x,z),s=edge.segment;
      if(p.dist>s.base.half+5 || Math.abs(this.city.roadElevation(edge.road,x,z)-e.y)>1.5)continue;
      const cuts=s.cuts;
      for(const side of [-1,1]){
        const [low,high]=railRange(s,side);
        for(let i=1;i<cuts.length;i++){
          const from=Math.max(cuts[i-1],low/s.length),to=Math.min(cuts[i],high/s.length);
          if(to<=from)continue;
          const offset=side*(s.base.half+BRIDGE_RAIL_OFFSET);
          const a=sectionPoint(s,from,offset),b=sectionPoint(s,to,offset);
          const rx=b[0]-a[0],rz=b[1]-a[1],length=Math.hypot(rx,rz);
          if(!length)continue;
          for(const lateral of [-.9,0,.9]){
            const oldX=Math.sin(e.yaw),oldZ=Math.cos(e.yaw);
            const px=e.x+oldX*2.2*sign-oldZ*lateral,pz=e.z+oldZ*2.2*sign+oldX*lateral;
            const sx=dx+(ux-oldX)*2.2*sign-(uz-oldZ)*lateral;
            const sz=dz+(uz-oldZ)*2.2*sign+(ux-oldX)*lateral;
            const denom=sx*rz-sz*rx;if(Math.abs(denom)<1e-8)continue;
            const ax=a[0]-px,az=a[1]-pz,t=(ax*rz-az*rx)/denom,u=(ax*sz-az*sx)/denom;
            if(t<0||t>1||u<0||u>1)continue;
            const cx=px+sx*t,cz=pz+sz*t;
            if(!railGap(gaps,cx,e.y,cz))return {x:cx,y:e.y,z:cz,normalSpeed:Math.abs(e.speed*(ux*rz-uz*rx)/length)};
          }
        }
      }
    }
    return null;
  }
}
