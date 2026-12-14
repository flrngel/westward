import {allowedLanes,bikeOffset,laneFits,laneOffset,pointAt} from './road-profile.js';
import {blocksLanePassage,vehicleFootprint,vehicleProfiles} from './vehicle-contact.js';

const length=a=>vehicleProfiles[a.kind??'ego']?.length??(a.kind==='bike'||a.kind==='loose-bike'?1.9:.64);
const width=a=>vehicleProfiles[a.kind??'ego']?.width??.65;
const crossing=n=>n.isJunction||n.signal||n.stop||n.crossing;
const mergeSeconds=2.6;
export const stoppedQueueGap=6;

export function entryLanes(edge,kind){
  const legal=allowedLanes(edge,kind),open=legal.filter(lane=>laneFits(edge,0,lane));
  return open.length?open:legal;
}
export function nearestLane(lanes,current){
  return lanes.reduce((best,lane)=>Math.abs(lane-current)<Math.abs(best-current)?lane:best,lanes[0]);
}

function signalsFromEndingLane(other,lane,ahead,part,along){
  const direction=other.indicator;
  if(direction!=='left'&&direction!=='right')return false;
  const from=lane+(direction==='left'?1:-1),edge=part.e;
  if(!allowedLanes(edge,other.kind).includes(from))return false;
  const [x,z]=pointAt(edge,other.t,laneOffset(edge,from));
  if(Math.hypot(other.x-x,other.z-z)>1.45)return false;
  // A manual or external driver announces a merge with a turn signal.
  // Measure how much of the signaller's lane is left on our common road.
  const preview=ahead.slice(ahead.indexOf(part)).map(p=>({e:p.e,gap:p.gap-along}));
  // The far-side crosswalk can split a straight road into two map edges.
  // Only a real branching junction ends this sightline to the taper.
  return laneRoom(other,from,preview,45,n=>n.isJunction)<=45;
}

// At a divided fork two stopped cars can still face the incoming road
// while the lane tangents ahead have turned. Projecting their rectangles
// on the new tangent alone can make each car appear to lead the other.
function clearsStoppedAdjacent(a,other){
  const edge=a.edge;
  if(!edge.segment.forks||other.edge!==edge||!other.id||!vehicleProfiles[other.kind]||
     a.lane===other.lane||a.merge||other.merge||a.laneConnection||other.laneConnection||
     a.requestedLane!=null||other.requestedLane!=null||a.speed>1.5||other.speed>.25||
     Math.cos(a.yaw-other.yaw)<.9)return false;
  const ahead=(other.t-a.t)*edge.length;
  if(ahead<0||ahead>length(a)/2)return false;
  const offset=laneOffset(edge,a.lane),start=a.t*edge.length;
  const reach=ahead+(length(a)+length(other))/2+1;
  if(start+reach>edge.length||!laneFits(edge,a.t,a.lane,width(a)+.5)||
     !laneFits(edge,(start+reach)/edge.length,a.lane,width(a)+.5))return false;
  let previous=[a.x,a.z];
  const steps=Math.ceil(reach/.5);
  for(let i=1;i<=steps;i++){
    const next=pointAt(edge,(start+reach*i/steps)/edge.length,offset);
    if(blocksLanePassage(previous,next,a,other,.25))return false;
    previous=next;
  }
  return true;
}

// Measure bumper gaps on the planned road, including its next geometry pieces.
// A driver signalling for a gap occupies it for other drivers' decisions.
function inspectLane(a,lane,ahead,near){
  let front=null,rear=null;
  for(const other of near){
    if(other===a||Math.abs(other.y-a.y)>2.7)continue;
    const part=!other.injury?.body&&ahead.find(p=>p.e===other.edge);
    const behind=!part&&!other.injury?.body&&other.edge?.b===a.edge.a&&Math.cos(other.edge.yaw-a.edge.yaw)>.75;
    // An approaching vehicle can be on the reverse of a later bend. Measure
    // it against our lane at its actual station, using the same road surface.
    const opposing=!part&&!behind&&!other.injury?.body&&other.edge&&
      ahead.find(p=>p.e.segment===other.edge.segment&&p.e.forward!==other.edge.forward);
    const edge=part||behind?other.edge:(opposing?.e??a.edge);
    const t=part||behind?other.t:(opposing?1-other.t:a.t);
    const nominal=laneOffset(edge,lane??a.lane);
    // Follow the vehicle's physical path while midway through a lane change.
    let offset=nominal;
    if(lane===null)offset=a.kind==='bike'?bikeOffset(edge):nominal+a.offset-laneOffset(a.edge,a.lane);
    const [x,z]=pointAt(edge,t,offset),dx=other.x-x,dz=other.z-z;
    let ux=edge.ux,uz=edge.uz;
    if(opposing||edge.segment.forks||edge.segment.shift){
      const delta=Math.min(.5,1/edge.length);
      const p=pointAt(edge,Math.max(0,t-delta),offset),q=pointAt(edge,Math.min(1,t+delta),offset);
      const d=Math.hypot(q[0]-p[0],q[1]-p[1]);
      if(d>.01){ux=(q[0]-p[0])/d;uz=(q[1]-p[1])/d;}
    }
    const along=part||opposing?(part||opposing).gap-(1-t)*edge.length:
      behind?-a.t*a.edge.length-(1-other.t)*edge.length:dx*ux+dz*uz;
    const side=Math.abs(dx*uz-dz*ux);
    const cos=Math.sin(other.yaw)*ux+Math.cos(other.yaw)*uz,sin=Math.abs(Math.sin(other.yaw)*uz-Math.cos(other.yaw)*ux);
    const zipper=part&&lane!==null&&lane===a.lane&&
      along>(length(a)+length(other))/2+Math.max(2,a.speed*.6+a.speed*a.speed/7)&&
      (other.requestedLane===lane||(other.requestedLane==null&&!other.merge&&vehicleProfiles[other.kind??'ego']&&
        cos>.9&&signalsFromEndingLane(other,lane,ahead,part,along)));
    const reserved=zipper||(lane!==null&&other.merge&&(part||behind)&&
      (other.lane===lane||other.merge.to===lane));
    // When following a rider on this carriageway, allow space for balance
    // and for a long vehicle's front corner to swing out on a bend.
    const passingRider=vehicleProfiles[a.kind]&&other.kind==='bike'&&!other.injury?.body&&part&&cos>.65;
    const sideClearance=passingRider?1.5:.12;
    if(!reserved&&side>(width(a)+width(other)*Math.abs(cos)+length(other)*sin)/2+sideClearance)continue;
    if(!reserved&&lane===a.lane&&vehicleProfiles[a.kind]&&clearsStoppedAdjacent(a,other))continue;
    const gap=Math.abs(along)-(length(a)+length(other)*Math.abs(cos)+width(other)*sin)/2;
    const current=along>=0?front:rear;
    if(current&&current.gap<=gap)continue;
    const vehicle={actor:other,gap,speed:other.speed*cos,mergeRequest:zipper};
    if(along>=0)front=vehicle;else rear=vehicle;
  }
  return {front,rear};
}

function followingSpeed(free,leader,headway,clearance){
  if(!leader)return free;
  const pace=Math.max(0,leader.speed);
  return Math.min(free,Math.max(0,pace+(leader.gap-clearance-pace*headway)/3));
}
function safeGap(view,speed){
  const {front,rear}=view;
  return (!front||front.gap>2+.55*speed+Math.max(0,speed-front.speed)*2) &&
    (!rear||rear.gap>2+.65*Math.max(0,rear.speed)+Math.max(0,rear.speed-speed)*2.5);
}

function canStartMerge(a,lane,distance,ahead,near,view,ending){
  let yielding;
  if(!safeGap(view,a.speed)){
    const rear=view.rear;
    // A stopped driver behind a taper can yield a shorter gap while the
    // leading car pulls away. Check the entire turn against its actual body.
    if(!ending||a.speed>.25||!rear||!rear.actor.brake||Math.abs(rear.actor.speed)>.25||
       rear.gap<.45||!safeGap({front:view.front,rear:null},a.speed))return false;
    yielding=rear.actor;
  }
  // An oncoming rider may be on a different map edge at a curved ramp.
  // Check the lane change and the space needed to clear it in road coordinates.
  const reach=distance+length(a)+Math.max(2,a.speed);
  const crossing=near.filter(b=>b===yielding||(!b.injury?.body&&vehicleFootprint(b.kind??'ego')&&
    Math.cos(b.yaw-a.yaw)<-.5&&Math.hypot(b.x-a.x,b.z-a.z)<reach+length(b)+Math.max(0,b.speed)));
  if(!crossing.length)return true;
  let previous=[a.x,a.z];
  for(const {e,gap} of ahead){
    const start=Math.max(0,gap-e.length),end=Math.min(reach,gap);
    const steps=Math.ceil((end-start)/2);
    const lanes=entryLanes(e,a.kind);
    const from=laneOffset(e,nearestLane(lanes,a.lane)),to=laneOffset(e,nearestLane(lanes,lane));
    for(let j=1;j<=steps;j++){
      const station=start+(end-start)*j/steps,t=1-(gap-station)/e.length;
      const u=Math.min(1,station/distance),blend=u*u*(3-2*u);
      const next=pointAt(e,t,from+(to-from)*blend);
      if(crossing.some(b=>blocksLanePassage(previous,next,a,b)))return false;
      previous=next;
    }
    if(end>=reach)break;
  }
  return true;
}

// When two approach lanes feed one exit, reserve space before the paths
// converge. Both drivers see the same order even on a curved junction.
function mergeYieldDistance(a,ahead,near){
  for(let i=1;i<ahead.length;i++){
    const {e:approach,gap}=ahead[i-1],exit=ahead[i].e;
    if(gap>35)break;
    if(!approach.b.isJunction||Math.cos(exit.yaw-approach.yaw)>.96)continue;
    const receiving=entryLanes(exit,a.kind);
    if(!receiving.length||allowedLanes(approach,a.kind).length<=receiving.length)continue;
    const target=nearestLane(receiving,a.lane);
    for(const b of near){
      const bicycle=b.kind==='bike'&&!b.injury?.body;
      if(!b.plan||(!bicycle&&(!vehicleProfiles[b.kind]||b.lane===a.lane)))continue;
      const holdAt=Math.max(0,gap-length(a)/2-Math.max(width(b),1.5)-1);
      // The curbside rider's physical arc can cross the inside car's
      // front corner even after the rider reaches the outgoing map edge.
      if(bicycle&&b.edge===exit&&b.t*exit.length<length(a)+2.5)return holdAt;
      const arrival=b.plan.indexOf(exit);
      if(arrival<0||(arrival===0?b.edge:b.plan[arrival-1])!==approach)continue;
      if(!bicycle&&nearestLane(entryLanes(exit,b.kind),b.lane)!==target)continue;
      let remaining=(1-b.t)*b.edge.length;
      for(let j=0;j<arrival;j++)remaining+=b.plan[j].length;
      const priority=(length(a)+length(b))/2+1;
      const beside=Math.abs(gap-remaining)<=priority;
      const winsTie=bicycle||Math.abs(b.lane-target)<Math.abs(a.lane-target)||
        (Math.abs(b.lane-target)===Math.abs(a.lane-target)&&b.id<a.id);
      if((beside&&winsTie)||remaining<gap-priority)return holdAt;
    }
  }
  return Infinity;
}

// Distance until a lane tapers out or becomes restricted. A junction ends this
// search: the outgoing road has its own lane numbering after the turn.
function laneRoom(a,lane,ahead,horizon,stopAt=crossing){
  for(const {e,gap} of ahead){
    const start=gap-e.length,from=e===a.edge?a.t:0,to=Math.min(1,(horizon-start)/e.length);
    if(!allowedLanes(e,a.kind).includes(lane))return Math.max(0,start);
    const fits=t=>laneFits(e,t,lane,width(a)+.3);
    if(!fits(from))return Math.max(0,start+from*e.length);
    // Use the profile breaks as well as the far end to catch short lane drops.
    const stops=e.segment.cuts.map(t=>e.forward?t:1-t).filter(t=>t>from&&t<to).sort((a,b)=>a-b);
    let previous=from;
    for(const t of [...stops,to]){
      if(!fits(t)){
        let low=previous,high=t;
        for(let i=0;i<8;i++){const mid=(low+high)/2;if(fits(mid))low=mid;else high=mid;}
        return Math.max(0,start+low*e.length);
      }
      previous=t;
    }
    if(gap>=horizon||stopAt(e.b))break;
  }
  return Infinity;
}

export function laneDecision(sim,a,ahead,near,free,headway,controlGap,turningLane=null){
  if(vehicleProfiles[a.kind])controlGap=Math.min(controlGap,mergeYieldDistance(a,ahead,near));
  const physicalPath=Boolean(a.merge)||a.kind==='bike';
  const view=inspectLane(a,physicalPath?null:a.lane,ahead,near);
  const lead=view.front;
  // Leave a stopped queue enough space for a driver to pull out once a gap opens.
  const queueGap=lead?.speed<1?stoppedQueueGap:2.3;
  // A signalling driver still needs room to turn the rear of the vehicle
  // into the opening. Leave half its length beyond normal following space.
  const clearance=lead?.mergeRequest?queueGap+length(lead.actor)/2:queueGap;
  const distance=Math.max(7,length(a)+2.5,a.speed*2.9);
  const horizon=distance+Math.max(10,a.speed*1.4);
  const motor=a.kind!=='bike';
  let targetView;
  if(a.merge){
    targetView=inspectLane(a,a.merge.to,ahead,near);
    const stalled=a.merge.progress<.08&&a.speed<.15&&sim.elapsed>a.merge.start+2.5;
    if(stalled||(a.merge.progress===0&&(controlGap<distance+length(a)/2||
      !canStartMerge(a,a.merge.to,a.merge.distance,ahead,near,targetView,Number.isFinite(a.laneEnd))))){
      a.merge=null;a.mergeAt=sim.elapsed+(stalled?3:.5);
    }
  }else if(motor&&sim.elapsed>=a.mergeAt){
    a.mergeAt=sim.elapsed+.4+sim.random()*.35;
    const room=laneRoom(a,a.lane,ahead,horizon);
    const ending=Number.isFinite(room);
    const pace=followingSpeed(free,lead,headway,clearance);
    const junction=ahead.find(p=>crossing(p.e.b));
    const approach=Math.min(controlGap,junction?junction.gap-length(a)/2-3:Infinity);
    const justEntered=a.laneConnection||(crossing(a.edge.a)&&a.t*a.edge.length<length(a)/2+2);
    const prepare=turningLane!==null&&turningLane!==a.lane;
    const canPass=turningLane===null&&lead&&lead.actor.kind!=='pedestrian'&&free-pace>1.2&&a.indicator==='off';
    const canPullOut=!lead||lead.speed>1||lead.gap>length(a)*.85;
    // A queue can leave the last car at a taper's stop bar. When the
    // intersection releases, let it zipper into a continuing through lane.
    const exit=junction&&ahead[ahead.indexOf(junction)+1]?.e;
    // The receiving road may bend sharply. If the merge and the car's
    // nose fit before the junction, its downstream angle does not prevent
    // a stopped driver from taking the open lane on this carriageway.
    const fitsBeforeTurn=exit&&junction.e.road.name&&junction.e.road.name===exit.road.name&&
      junction.gap>=distance+length(a)/2+a.speed*.6;
    const lateMerge=ending&&room<distance&&a.speed<1.5&&controlGap>distance+length(a)/2&&
      exit&&(fitsBeforeTurn||Math.cos(exit.yaw-junction.e.yaw)>.97);
    a.requestedLane=null;
    if(free>.1&&canPullOut&&((!justEntered&&approach>distance+a.speed*.65)||lateMerge)&&(ending||prepare||canPass)){
      let best=null,bestScore=ending||prepare?-Infinity:pace+1.2;
      const legal=allowedLanes(a.edge,a.kind);
      for(const lane of [a.lane-1,a.lane+1]){
        if(!legal.includes(lane))continue;
        if(prepare&&Math.abs(lane-turningLane)>=Math.abs(a.lane-turningLane))continue;
        if(lateMerge&&(!allowedLanes(exit,a.kind).includes(lane)||!laneFits(exit,0,lane,width(a)+.3)))continue;
        // A short passing pocket can fit the outward move but taper out
        // while we are beside the leader. Leave a full vehicle gap and
        // enough lane to come back before the usable width disappears.
        const pass=canPass&&!ending&&!prepare;
        const required=pass?Math.max(horizon,lead.gap+length(lead.actor)+length(a)+stoppedQueueGap+distance):
          ending?Math.max(distance,room+length(a)):horizon;
        const available=laneRoom(a,lane,ahead,Math.max(horizon,required));
        if(available<required)continue;
        if((ending||prepare)&&a.requestedLane===null)a.requestedLane=lane;
        const target=inspectLane(a,lane,ahead,near);
        if(!canStartMerge(a,lane,distance,ahead,near,target,ending))continue;
        const cost=target.rear?Math.max(0,target.rear.speed-a.speed)*.3:0;
        const score=followingSpeed(free,target.front,headway,2.3)-cost;
        if(score>bestScore){best=lane;bestScore=score;targetView=target;}
      }
      if(best!==null){
        a.merge={to:best,progress:0,start:sim.elapsed+.6,distance,
          finishBeforeTurn:Boolean(lateMerge&&fitsBeforeTurn&&Math.cos(exit.yaw-junction.e.yaw)<=.97)};
        a.requestedLane=null;
      }
    }
    a.laneEnd=room;
  }
  let speed=followingSpeed(free,lead,headway,clearance),gap=lead?lead.gap-.65:Infinity;
  if(a.merge){
    // Once moving out, creep forward into the reserved space while the actual
    // bumper still clears the old leader. Never translate a stationary car.
    const aheadMerging=lead&&(lead.actor.requestedLane===a.merge.to||lead.actor.merge?.to===a.merge.to);
    if(sim.elapsed>=a.merge.start&&!aheadMerging)speed=followingSpeed(free,lead,headway,.7);
    speed=followingSpeed(speed,targetView.front,headway,2.3);
    if(a.merge.finishBeforeTurn){
      // Signal at the taper, then keep longitudinal travel within the
      // distance available for the full time-limited lateral maneuver.
      speed=sim.elapsed<a.merge.start?0:Math.min(speed,a.merge.distance/mergeSeconds);
    }
    if(targetView.front)gap=Math.min(gap,targetView.front.gap-.65);
    a.indicator=a.merge.to>a.lane?'right':'left';
  }else if(motor){
    if(a.requestedLane!=null)a.indicator=a.requestedLane>a.lane?'right':'left';
    gap=Math.min(gap,(a.laneEnd??Infinity)-length(a)/2);
  }
  return {speed,gap:Math.min(gap,controlGap)};
}

export function moveInLane(a,e,travel,dt,now){
  if(a.kind==='bike')return bikeOffset(e);
  const from=laneOffset(e,a.lane),merge=a.merge;
  if(!merge||now<merge.start)return from;
  merge.progress=Math.min(1,merge.progress+Math.min(travel/merge.distance,dt/mergeSeconds));
  const u=merge.progress,smooth=u*u*(3-2*u);
  const to=laneOffset(e,merge.to);
  if(u===1){
    a.lane=merge.to;a.merge=null;a.laneEnd=Infinity;a.mergeAt=now+4;a.decisionAt=0;
  }
  return from+(to-from)*smooth;
}
