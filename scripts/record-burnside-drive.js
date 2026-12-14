import {Graphics} from '../src/graphics.js';
import {Simulation} from '../src/simulation.js';
import {loadMap} from '../src/load-map.js';
import {readRoadAnchor} from '../src/road-recovery.js';
import {ll} from '../src/road-utils.js';
import {spec, DT} from '../src/experiment-spec.js';
import {renderMap} from '../src/route-map.js';

export async function startBurnsideDrive(canvas, cameraIds) {
  const {data, net, walking} = await loadMap();
  const gfx = new Graphics(canvas, data, 'studio');
  const roadAnchor = readRoadAnchor(net, new URLSearchParams('near=6463347344,40723784,0.18617'));
  if (!roadAnchor) throw new Error('Burnside benchmark start is unavailable');
  const sim = new Simulation(data, gfx.city, net, walking, {ephemeral: true, roadAnchor});
  if (sim.initialSeed !== 8421) throw new Error('Burnside benchmark requires seed 8421');
  sim.lockstep = true;
  sim.setMode('agent');
  function update() {
    while (gfx.city.update(sim.ego.x, sim.ego.z, gfx.quality, sim.railGaps)) { /* finish streaming visible blocks */ }
    gfx.update(sim);
  }
  function capture(id, width) {
    return gfx.capture(id, width, width * 9 / 16).toDataURL('image/jpeg', .89).split(',')[1];
  }
  function telemetry() {
    const car = sim.ego;
    return {frame: sim.frame, time: sim.elapsed, odo: car.odometer, speed: car.speed, gear: car.gear,
      motion: car.motion, collisions: car.collisions, ...sim.safety.current.counts, coords: ll(car.x, car.z),
      street: car.edge.road.name, remaining: sim.remaining(), disabled: sim.disabled, arrived: sim.arrived,
      actors: sim.actors.length, vehicles: sim.actors.filter(a => ['car','bus','van'].includes(a.kind)).length};
  }
  update();
  const start = {version: spec.simulatorVersion, episode: sim.safety.current.episodeId,
    seed: sim.initialSeed, density: sim.density, population: sim.population ?? null, start: telemetry()};
  const map = document.createElement('canvas');
  function operatorMap() {
    renderMap(map, sim, 'follow', null, {width:374,height:222});
    return map.toDataURL('image/png').split(',')[1];
  }
  const observe = () => Object.fromEntries(cameraIds.map(id => [id, capture(id, 640)]));
  function advance(action) {
    sim.command(action);
    const shots = [];
    // Controls at 5 Hz, video at 20 Hz, normal simulation physics at 60 Hz.
    for (let shot = 0; shot < 4 && !sim.disabled && !sim.arrived; shot++) {
      for (let tick = 0; tick < 3 && !sim.disabled && !sim.arrived; tick++) sim.step(DT);
      update();
      shots.push({image: capture('front-main', 960), op: telemetry()});
    }
    return shots;
  }
  return {start, observe, advance, operatorMap};
}
