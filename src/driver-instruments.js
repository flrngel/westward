// Driver-facing instruments for the opt-in local driver. Coordinates are relative
// to the vehicle: forward and right are positive, distances are metres.
import {allowedLanes, laneFits, laneOffset, pointAt} from './road-profile.js';
import {ll, speedLimit} from './road-utils.js';
import {STEERING_GEOMETRY} from './steering.js';
import {vehicleFootprint,vehicleProfiles} from './vehicle-contact.js';

const degrees = radians => radians * 180 / Math.PI;
function bodyPoint(ego, x, z) {
  const dx = x - ego.x, dz = z - ego.z;
  return {
    rightM: dz * Math.sin(ego.yaw) - dx * Math.cos(ego.yaw),
    forwardM: dx * Math.sin(ego.yaw) + dz * Math.cos(ego.yaw),
  };
}

function routePreview(sim) {
  const ego = sim.ego;
  if (sim.arrived || !sim.reachable || sim.offRouteSince != null || ego.motion !== 'road' || sim.route[sim.routeIndex] !== ego.edge) return [];
  const lanes = allowedLanes(ego.edge).filter(lane => laneFits(ego.edge, ego.t, lane));
  if (!lanes.length) return [];
  const currentLane = lanes.reduce((best, lane) => {
    const distance = i => Math.abs(bodyPoint(ego, ...pointAt(ego.edge, ego.t, laneOffset(ego.edge, i))).rightM);
    return distance(lane) < distance(best) ? lane : best;
  });
  const points = [];
  for (const lookahead of [8, 18, 35]) {
    let remaining = lookahead;
    for (let i = sim.routeIndex; i < sim.route.length; i++) {
      const edge = sim.route[i], start = i === sim.routeIndex ? ego.t : 0;
      const end = i === sim.route.length - 1 ? sim.goal.t : 1;
      const span = Math.max(0, end - start) * edge.length;
      if (remaining > span && i < sim.route.length - 1) { remaining -= span; continue; }
      const t = start + Math.min(span, remaining) / edge.length;
      const usable = allowedLanes(edge).filter(lane => laneFits(edge, t, lane));
      if (!usable.length) return points;
      const lane = usable.reduce((a,b) => Math.abs(a-currentLane) <= Math.abs(b-currentLane) ? a : b);
      points.push(bodyPoint(ego, ...pointAt(edge, t, laneOffset(edge, lane))));
      break;
    }
  }
  return points;
}

export function instruments(sim, telemetry) {
  const ego = sim.ego, [lon,lat] = ll(ego.x,ego.z);
  const traffic = {car:0, van:0, bus:0, bike:0, pedestrian:0};
  // Idealized same-height range along the front bumper corridor. No actor IDs,
  // future intents, or signal phase are delivered to the model.
  let lead = null;
  for (const actor of sim.actors) {
    traffic[actor.kind] = (traffic[actor.kind] || 0) + 1;
    if (Math.abs(ego.y - actor.y) > 2.8) continue;
    const {rightM, forwardM} = bodyPoint(ego, actor.x, actor.z);
    const angle = actor.yaw - ego.yaw, body = vehicleFootprint(actor.kind);
    const length = body ? body.length / 2 : .32, halfWidth = body ? body.width / 2 : .4;
    const width = Math.abs(Math.cos(angle)) * halfWidth + Math.abs(Math.sin(angle)) * length;
    if (Math.abs(rightM) > vehicleProfiles.ego.width / 2 + width || forwardM <= 0) continue;
    const gapM = Math.max(0, forwardM - vehicleProfiles.ego.length / 2 - Math.abs(Math.cos(angle))*length - Math.abs(Math.sin(angle))*halfWidth);
    if (gapM <= 35 && (!lead || gapM < lead.gapM)) {
      lead = {gapM, speedMps: actor.speed * Math.cos(angle), kind: actor.kind};
    }
  }
  return {
    steeringGeometry:STEERING_GEOMETRY,
    telemetry: {...telemetry, lateralMps:ego.sideSpeed, rollRateRadS:ego.rollRate, motion:ego.motion, collisions:ego.collisions, pitchDeg:degrees(ego.pitch),
      rollDeg:degrees(ego.roll), verticalMps:ego.vy, altitudeM:ego.y, latitude:lat, longitude:lon,
      headingDeg:(540-degrees(ego.yaw))%360},
    navigation: {origin:sim.origin.label, destination:sim.destination.label, street:ego.edge.road.name,
      speedLimitMph:ego.motion==='road' ? speedLimit(ego.edge.road) : null, reachable:sim.reachable,
      arrived:sim.arrived, remainingM:sim.remaining(), nextTurn:sim.nextTurn(), preview:routePreview(sim)},
    surroundings:{weather:sim.weather, trafficDensity:sim.density, traffic, lead},
  };
}
