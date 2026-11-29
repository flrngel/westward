import {roadLayout} from './road-profile.js';
export {pointAt,laneOffset} from './road-profile.js';
export const clamp = (n, low, high) => Math.max(low, Math.min(high, n));
export const radians = Math.PI / 180;
export const MILES = 1609.344;
export const MPH = 2.23693629;
export function roadWidth(road) {
  return 2*roadLayout(road).half;
}
export function project(e,x,z) {
  const t = clamp(((x-e.a.x)*e.ux+(z-e.a.z)*e.uz)/e.length,0,1);
  return { t, dist:Math.hypot(x-e.a.x-e.dx*t,z-e.a.z-e.dz*t) };
}
export function local(lon,lat) {
  return [(lon+122.68)*111320*Math.cos(45.52*radians),(45.52-lat)*111320];
}
export function ll(x,z) {
  return [-122.68+x/(111320*Math.cos(45.52*radians)),45.52-z/111320];
}
export function speedLimit(road) {
  return Number(road.speedMph) || (/motorway/.test(road.kind) ? 55 : /trunk|primary/.test(road.kind) ? 35 : 25);
}
export const locations = [
  {id:'burnside', label:'Burnside Bridge', district:'Old Town', point:local(-122.66777,45.52306), street:/burnside/i, west:true},
  {id:'pearl', label:'Pearl District', district:'Pearl District', point:local(-122.68273,45.52645), street:/11th|glisan/i},
  {id:'slabtown', label:'Slabtown', district:'Slabtown', point:local(-122.69445,45.53653), street:/21st|thurman/i},
  {id:'downtown', label:'Pioneer Square', district:'Downtown', point:local(-122.67928,45.51887), street:/broadway|morrison/i},
  {id:'nike', label:'Nike World Headquarters', district:'Beaverton', point:local(-122.824866,45.50708), street:/^Southwest Murray Boulevard$/},
  {id:'beaverton', label:'Downtown Beaverton', district:'Beaverton', point:local(-122.80353,45.48615), street:/broadway|hall|watson/i},
];
