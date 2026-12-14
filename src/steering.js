import {clamp, radians} from './road-utils.js';

// Representative sedan parameters. Wheel angles and yaw rate are positive to
// the driver's right; the map's +Y rotation has the opposite sign.
export const WHEEL_LOCK=450;
const ratio=14.5, frontAxle=1.42, rearAxle=1.38, wheelbase=frontAxle+rearAxle;
export const STEERING_GEOMETRY = Object.freeze({wheelbaseM:wheelbase, steeringRatio:ratio, lockDeg:WHEEL_LOCK});
const mass=1810, inertia=2900;
const approach=(x,target,step)=>x+clamp(target-x,-step,step);

export function updateRack(car,action,dt){
  let target,rate;
  if(action.steerKeys!==undefined){
    const direction=action.steerKeys;
    if(direction){
      target=direction*WHEEL_LOCK;
      // Small corrections are easier at cruising speed. Countersteer remains quick.
      rate=direction*car.wheelDeg<0?365:240/(1+.065*Math.abs(car.speed));
    }else{
      target=0;
      // Tyres self-align as the car rolls. At rest the rack holds its angle.
      rate=Math.min(1,Math.abs(car.speed)/3)*Math.min(285,36+Math.abs(car.wheelDeg)*1.9);
    }
  }else{
    target=clamp(action.steer??0,-1,1)*WHEEL_LOCK;rate=520;
  }
  car.wheelDeg=approach(car.wheelDeg,target,rate*dt);
  car.roadWheel=car.wheelDeg*radians/ratio;
  car.steer=car.wheelDeg/WHEEL_LOCK;
}

export function frontWheelAngle(centerAngle,axleX){
  const curvature=Math.tan(centerAngle)/wheelbase;
  return Math.atan(wheelbase*curvature/(1+axleX*curvature));
}

export function groundMotion(car,dt,friction){
  const v=car.speed,delta=car.roadWheel;
  const rollingYaw=v*Math.tan(delta)/wheelbase;
  const rollingSide=rearAxle*rollingYaw;
  // Geometric rear-axle rolling at parking speed and in reverse. At speed,
  // front and rear slip generate lateral forces and a yaw moment about the CG.
  const blend=clamp((v-3)/3,0,1);
  let yawRate=rollingYaw,sideSpeed=rollingSide;
  if(blend>0){
    const gf=mass*9.81*rearAxle/wheelbase*friction,gr=mass*9.81*frontAxle/wheelbase*friction;
    const frontSlip=delta-Math.atan2(car.sideSpeed+frontAxle*car.yawRate,v);
    const rearSlip=-Math.atan2(car.sideSpeed-rearAxle*car.yawRate,v);
    const ff=gf*Math.tanh(82000*frontSlip/gf),fr=gr*Math.tanh(88000*rearSlip/gr);
    const fy=ff*Math.cos(delta);
    const dynamicYaw=car.yawRate+(frontAxle*fy-rearAxle*fr)/inertia*dt;
    const dynamicSide=car.sideSpeed+((fy+fr)/mass-v*car.yawRate)*dt;
    yawRate+=blend*(dynamicYaw-rollingYaw);sideSpeed+=blend*(dynamicSide-rollingSide);
    car.speed+=blend*(car.yawRate*car.sideSpeed-ff*Math.sin(delta)/mass)*dt;
  }
  const heading=car.yaw-yawRate*dt*.5;
  const dx=(Math.sin(heading)*car.speed-Math.cos(heading)*sideSpeed)*dt;
  const dz=(Math.cos(heading)*car.speed+Math.sin(heading)*sideSpeed)*dt;
  return {x:car.x+dx,z:car.z+dz,yaw:car.yaw-yawRate*dt,yawRate,sideSpeed};
}
