import meta from '../package.json' with {type:'json'};
import {CAMERAS} from './rig.js';
import {locations} from './road-utils.js';
import {DEFAULT_DENSITY,trafficPresets} from './traffic-presets.js';

export const DT=1/60;
export const DEFAULT_SCENARIO=Object.freeze({seed:8421,origin:'burnside',destination:'nike',routeIndex:0,onboard:false,
  weather:'clear',density:DEFAULT_DENSITY,population:null,signalOffset:0,quality:'atlas',maxTicks:36000,width:320,cameras:['front-main']});
export const spec={version:1,simulatorVersion:meta.version,dt:DT,defaults:DEFAULT_SCENARIO,
  locations:locations.map(({id,label})=>({id,label})),cameras:CAMERAS,widths:[160,320,640],
  ticks:[1,600],episodeTicks:[1,216000],seed:[0,0xffffffff],signalOffset:[0,3600],routeIndex:[0,2],
  weather:['clear','rain','dusk'],density:Object.keys(trafficPresets),quality:['atlas','studio'],
  population:{vehicles:[0,180],pedestrians:[0,60],bicycles:[0,24]},
  action:{steer:[-1,1],throttle:[0,1],brake:[0,1],gear:['P','N','D','R'],indicator:['off','left','right','hazard']},
  reward:{routeProgressPerMeter:1,vehicleCollision:-10,pedestrianContact:-50,cyclistContact:-50,arrival:100,disabled:-100}};
