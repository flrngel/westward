import {allowedLanes,laneOffset,laneFits,pointAt} from '/src/road-profile.js';
import {speedLimit} from '/src/road-utils.js';
export function commute(s){
 const ego=s.ego,path=s.route.slice(),starts=[];let end=-ego.t*ego.edge.length;
 for(const edge of path){starts.push(end);end+=edge.length;}
 function edgeAt(station){
   let lo=0,hi=starts.length;
   while(lo+1<hi){
     const mid=Math.floor((lo+hi)/2);
     if(starts[mid]<=station)lo=mid;
     else hi=mid;
   }
   return lo;
 }
 const cars=[];
 function build(station,oncoming,k){
   const j=edgeAt(station),along=path[j],e=oncoming?along.b.out.find(edge=>edge.b===along.a&&edge.drivable):along;
   if(!e)return;
   const fraction=(station-starts[j])/along.length,t=oncoming?1-fraction:fraction;
   if(t<0||t>1)return;
   const lanes=allowedLanes(e).filter(l=>laneFits(e,t,l,2));
   if(!lanes.length)return;
   const lane=lanes[k%lanes.length],offset=laneOffset(e,lane),[x,z]=pointAt(e,t,offset),kind=k%13===5?'van':'car';
   const pace=.81+s.random()*.18,cruise=speedLimit(e.road)*.44704*pace;
   const plan=oncoming?[]:path.slice(j+1);
   const a={id:'commuter-'+k,kind,edge:e,t,x,z,y:s.city.roadElevation(e.road,x,z),yaw:e.yaw,lane,offset,speed:0,desired:cruise,cruise,cruiseRatio:pace,plan,decisionAt:0,mergeAt:s.random(),brake:0,indicator:'off',color:[0x5b7b92,0xffffff,0xb58871,0x354c49,0xa3b3bd,0x744743,0xa7a99c][k%7]};
   cars.push({a,x,z,fired:false});
 }
 let k=0;
 for(let n=24;n<end+1;n+=41+s.random()*42)build(n,false,k++);
 for(let n=33;n<end;n+=48+s.random()*52)build(n,true,k++);
 s.actors=[];s.grid.update(s);
 s.trafficUpdate=()=>{
  // Activate each scheduled trip once as it enters the local simulation region.
  // Once activated each car follows the ordinary signal and car-following rules.
  s.actors=s.actors.filter(a=>Math.hypot(a.x-ego.x,a.z-ego.z)<320);
  for(const c of cars){
   if(c.fired||Math.hypot(c.x-ego.x,c.z-ego.z)>240)continue;
   c.fired=true;const a=c.a;
   const conflict=[ego,...s.actors].some(b=>Math.abs(a.y-b.y)<2.7&&Math.hypot(a.x-b.x,a.z-b.z)<8);
   if(!conflict){s.surfaces.fitVehicle(a,a.kind);s.actors.push(a);}
  }
 };
 s.trafficUpdate();s.grid.update(s);
}
