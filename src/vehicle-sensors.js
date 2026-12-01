// A wheel encoder and body-mounted IMU, sampled once per physics tick. The
// receiver integrates these measurements; no world pose or surrounding actor
// is part of the bus. Accelerations are gravity-compensated body accelerations.
const degrees=180/Math.PI;
const quantize=(value,resolution)=>Math.round(value/resolution)*resolution;

export function vehicleSample(car,previous,dt){
  const lateral=dt?(car.sideSpeed-previous.lateral)/dt+car.speed*car.yawRate:0;
  const longitudinal=dt?(car.speed-previous.speed)/dt-car.sideSpeed*car.yawRate:0;
  previous.lateral=car.sideSpeed;
  previous.speed=car.speed;
  return {
    wheelSpeedMps:quantize(car.speed,.01), yawRateDegS:quantize(car.yawRate*degrees,.005),
    lateralAccelMps2:quantize(lateral,.01), longitudinalAccelMps2:quantize(longitudinal,.01),
    pitchDeg:quantize(car.pitch*degrees,.05), rackDeg:quantize(car.wheelDeg,.1),
    gear:car.gear, throttle:quantize(car.throttle,.001), brake:quantize(car.brake,.001)
  };
}
