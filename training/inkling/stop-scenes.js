// Offline scenario labels. The policy process receives only camera JPEGs, instruments and navigation.
import { Vector3 } from 'three';
import { CAMERAS } from '/src/rig.js';
import { roadWidth, speedLimit } from '/src/road-utils.js';
import { loadMap } from '/src/load-map.js';
import { Graphics } from '/src/graphics.js';
import { Simulation } from '/src/simulation.js';
import { laneOffset, pointAt } from '/src/road-profile.js';
import { signalState } from '/src/traffic-signals.js';
import { vehicleSample } from '/src/vehicle-sensors.js';

export async function stopScenes() {
  const { data, net, walking } = await loadMap();
  const gfx = new Graphics(document.querySelector('canvas'), data, 'studio');
  const sim = new Simulation(data, gfx.city, net, walking, { ephemeral: true });
  const commute = sim.choices[2].edges;
  function distanceToEdge(point, edge) {
    const t = Math.max(
      0,
      Math.min(edge.length, (point.x - edge.a.x) * edge.ux + (point.z - edge.a.z) * edge.uz),
    );
    return Math.hypot(point.x - edge.a.x - edge.ux * t, point.z - edge.a.z - edge.uz * t);
  }
  const sites = [];
  for (const e of net.edges) {
    if (!e.drivable || !e.b.stop || e.b.signal || e.light || e.length < 45 || !e.road.name)
      continue;
    if (sites.some((s) => Math.hypot(s.b.x - e.b.x, s.b.z - e.b.z) < 320)) continue;
    if (commute.some((s) => distanceToEdge(e.b, s) < 180)) continue;
    if (!e.b.out.some((o) => o.drivable && e.ux * o.ux + e.uz * o.uz > 0.85)) continue;
    sites.push(e);
    if (sites.length === 12) break;
  }
  let edge, previous, samples, dwell, depart, passed, initial, groundTruth, lastAction;
  function distance() {
    return (edge.b.x - sim.ego.x) * edge.ux + (edge.b.z - sim.ego.z) * edge.uz - 2;
  }
  function start(index) {
    edge = sites[index];
    initial = 28 + (index % 4) * 2;
    const t = 1 - (initial + 2) / edge.length,
      [x, z] = pointAt(edge, t, laneOffset(edge, 0));
    sim.density = 'empty';
    sim.weather = index % 3 === 1 ? 'dusk' : 'clear';
    sim.reset('burnside', 'nike', 91371 + index, { start: { x, z, t, yaw: edge.yaw, edge } });
    sim.lockstep = true;
    sim.setMode('agent');
    sim.ego.speed = 5 + (index % 4);
    previous = { speed: sim.ego.speed, lateral: 0 };
    samples = [vehicleSample(sim.ego, previous, 0)];
    dwell = 0;
    depart = false;
    passed = false;
    gfx.configure('studio', sim.weather);
    return {
      site: String(edge.road.wayId) + '-' + edge.segment.index,
      seed: 91371 + index,
      split: index % 6 === 4 ? 'validation' : index % 6 === 5 ? 'test' : 'train',
      weather: sim.weather,
    };
  }
  function observation(maskSigns = false) {
    const e = sim.ego;
    while (gfx.city.update(e.x, e.z, 'studio', sim.railGaps)) {}
    gfx.update(sim);
    const batch = gfx.streetSignals.batches.stop;
    if (batch && maskSigns) batch.visible = false;
    const canvas = document.createElement('canvas');
    canvas.width = 1280;
    canvas.height = 540;
    const ctx = canvas.getContext('2d');
    const tiles = [
      ['front-main', 0, 0, 640],
      ['front-wide', 640, 0, 320],
      ['front-narrow', 960, 0, 320],
      ['rear', 640, 180, 320],
      ['left-repeater', 960, 180, 320],
      ['left-pillar', 0, 360, 320],
      ['right-pillar', 320, 360, 320],
      ['right-repeater', 640, 360, 320],
    ];
    try {
      for (const [name, x, y, w] of tiles) ctx.drawImage(gfx.capture(name, w, (w * 9) / 16), x, y);
      return canvas.toDataURL('image/jpeg', 0.92).split(',')[1];
    } finally {
      if (batch) batch.visible = true;
    }
  }
  function next() {
    const d = distance(),
      v = sim.ego.speed,
      atLine = d <= 4.3 && d >= 2.35;
    if (v < 0.12 && atLine) dwell += 0.2;
    else if (!depart) dwell = 0;
    if (dwell >= 1.2) depart = true;
    const target = depart ? 4 : Math.sqrt(2 * 1.7 * Math.max(0, d - 3.45));
    const acc = depart ? 1.6 : Math.max(-5, Math.min(1.5, 1.8 * (target - v)));
    const force = acc + 0.92 - 9.81 * Math.sin(sim.ego.pitch);
    lastAction = {
      steer: 0,
      throttle: Math.max(0, Math.min(0.65, force / 5.1)),
      brake: Math.max(0, Math.min(1, -force / 8.5)),
    };
    if (!depart && d <= 3.8) lastAction = { steer: 0, throttle: 0, brake: 0.65 };
    groundTruth = {
      distanceM: d,
      speedMps: v,
      completeStop: dwell >= 1.2,
      label: depart ? 'creep' : atLine && v < 0.5 ? 'hold' : 'approach_stop',
    };
    const packet = {
      jpeg: observation(),
      samples,
      frame: sim.frame,
      nav: { limitMph: speedLimit(edge.road), nextTurn: null },
      evaluation: groundTruth,
    };
    samples = [];
    sim.command(lastAction);
    for (let i = 0; i < 12; i++) {
      sim.step(1 / 60);
      samples.push(vehicleSample(sim.ego, previous, 1 / 60));
    }
    passed = distance() <= -1;
    return {
      ...packet,
      done: passed || sim.disabled || sim.frame >= 900,
      passed,
      contacts: sim.ego.collisions + sim.safety.current.counts.contacts,
    };
  }
  const lights = [];
  for (const e of net.edges) {
    if (!e.drivable || !e.light || e.length * e.light.t < 40 || e.road.tunnel) continue;
    if ([...sites, ...lights].some((s) => Math.hypot(s.b.x - e.b.x, s.b.z - e.b.z) < 320)) continue;
    if (commute.some((s) => distanceToEdge(e.b, s) < 180)) continue;
    lights.push(e);
    if (lights.length === 12) break;
  }
  function controlExposure(kind, i, range, condition) {
    const site = (kind === 'sign' ? sites : lights)[i];
    const t = (kind === 'sign' ? 1 : site.light.t) - range / site.length;
    const [x, z] = pointAt(site, t, laneOffset(site, 0));
    sim.density = 'empty';
    sim.weather = i % 3 === 1 ? 'dusk' : 'clear';
    sim.reset('burnside', 'nike', 93213 + i, { start: { edge: site, t, x, z, yaw: site.yaw } });
    sim.lockstep = true;
    sim.setMode('agent');
    if (kind === 'light') {
      let t = 0;
      while (t < 600 && signalState(site, t) !== condition) t += 0.25;
      if (t >= 600) throw Error('Signal phase unavailable');
      sim.signalOffset = t;
    }
    gfx.configure('studio', sim.weather);
    const jpeg = observation(condition === 'absent');
    // Evaluator-only projection. A visible pixel change at the intended control validates the label.
    let wx, wy, wz;
    if (kind === 'light') {
      const {
        entry,
        head: [hx, hz],
        pole: [px, pz],
      } = site.light;
      wx = hx - entry.ux * 0.176;
      wz = hz - entry.uz * 0.176;
      wy =
        gfx.city.roadElevation(entry.road, px, pz) +
        6.04 -
        ['red', 'amber', 'green'].indexOf(condition) * 0.42;
    } else {
      const w = roadWidth(site.road) / 2 + 0.35;
      wx = site.b.x - site.uz * w - site.ux * 2.08;
      wz = site.b.z + site.ux * w - site.uz * 2.08;
      wy = gfx.city.roadElevation(site.road, wx, wz) + 2.58;
    }
    const projections = {};
    for (const name of ['front-main', 'front-wide', 'front-narrow']) {
      const width = name === 'front-main' ? 640 : 320,
        height = (width * 9) / 16;
      gfx.alignSensor(
        gfx.sensor,
        CAMERAS.find((c) => c.id === name),
        width / height,
      );
      gfx.sensor.updateMatrixWorld(true);
      const point = new Vector3(wx, wy, wz).project(gfx.sensor);
      if (Math.abs(point.x) < 0.99 && Math.abs(point.y) < 0.99 && point.z > 0 && point.z < 1)
        projections[name] = [
          Math.round(((point.x + 1) * width) / 2),
          Math.round(((1 - point.y) * height) / 2),
        ];
    }
    return {
      jpeg,
      projections,
      site: String(site.road.wayId) + '-' + site.segment.index,
      split: i % 6 === 4 ? 'validation' : i % 6 === 5 ? 'test' : 'train',
    };
  }
  return {
    count: sites.length,
    lightCount: lights.length,
    start,
    next,
    masked: () => observation(true),
    controlExposure,
  };
}
