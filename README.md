# Westward

**A local driving simulator for Portland, Oregon** · [Run it](#run-locally) · [What D1 decided](docs/r850.md) · [Halo experiment](https://github.com/flrngel/halo#westward)

Burnside Bridge → Nike World Headquarters · 8.97 mi · 37:26 in simulation · Full drive at 8×

https://github.com/user-attachments/assets/b04b7b24-fac5-4230-b585-32fa33f94528

[Play the original MP4](https://flrngel-westward.static.hf.space/drive.mp4) · [Inspect the run](docs/results/r850.json) · [Watch the experiment on YouTube](https://youtu.be/ELs-PaCkbrw)

Westward lets you drive through Portland, write a controller or put a local vision model behind the wheel. Eight cameras feed a reconstruction of the road and traffic. The planner proposes short paths, LiquidAI D1 picks one, and the controller turns that choice into steering and pedal commands. The operator can compare the estimates with a separate view of the simulation.

On West Burnside Street, D1 picked a lane change. **Two tenths of a second later it chose to cancel it.** [See both decisions and all 16 possible maneuvers](docs/r850.md#one-lane-change-in-two-decisions).

| Experiment | Result |
| --- | --- |
| [Local R850 drive](docs/r850.md) on traffic seed 61583 | Reached the Nike entrance after 14.43 km with zero contacts and zero red-light crossings. The drive ran 7:26 past the 30-minute target. |
| [Later Halo post-training experiment](https://github.com/flrngel/halo/tree/codex/ft-hf-westward-r850/competition/westward) | The adapted model matched 57 of 58 previously reviewed choices, up from 55. We tested the export in a separate 55-second drive. |

## Source and history

All 22 original development branches are merged into `main`. The default driver is R850. To run the native D1, recovery or early lane experiments, [prepare a research profile](research/README.md).

The [original R850 commit](https://github.com/flrngel/westward/tree/1782c055c8ba7902673f6d0115302c50eeb29402) contains the simulator and driver used in the full video. Follow its [commit history](https://github.com/flrngel/westward/commits/1782c055c8ba7902673f6d0115302c50eeb29402/) back to the first Portland map.

| Development line | Source |
| --- | --- |
| Native D1 road post-training | [`5b27226`](https://github.com/flrngel/westward/tree/5b27226ec88b07a5b940a6462dffd8ba4d4afa3e) · [Branch](https://github.com/flrngel/westward/tree/codex/d1-native-road-post-training) |
| Nike drive and later camera analysis | [`b3bb9c0`](https://github.com/flrngel/westward/tree/b3bb9c040d23fb3017890557566f60439694dfc3) · [Branch](https://github.com/flrngel/westward/tree/codex/d1-incumbent-time-returns) |
| Original simulator main branch | [`e0f43c3`](https://github.com/flrngel/westward/tree/e0f43c3386a8e3a48675fdbfc140a61dab0d9601) · [source/main](https://github.com/flrngel/westward/tree/source/main) |

The [Halo repository](https://github.com/flrngel/halo) contains the competition trainer, evaluator and submission. [Model and local checkpoints](https://huggingface.co/flrngel/westward-d1-halo-r850) · [Decision dataset](https://huggingface.co/datasets/flrngel/westward-d1-r850-decisions) · [Limitations](#limits-and-next-experiments)

## Run locally

Use Node.js 22.12 or later and a browser with WebGL 2 support.

```sh
npm ci
npm run build
npm start
```

Open the **Operator** link printed in the terminal. It grants local operator access. By default, the operator console uses port 4173 and the driver API uses port 4174. Use `npm run dev` for UI development.

Use **WASD or the arrow keys** to accelerate, steer, and brake. Hold A or D to wind the steering wheel. Drag around the wheel in Vehicle telemetry for precise turns. The wheel holds its angle at rest and self-centers as the car rolls. Space also brakes. Q and E toggle the turn signals. Hold **R** or press and hold **Hold to reverse** under the driving view to back up. Release to coast and use the brake to stop. Holding R during live AI driving takes manual control. From a mounted-camera view, engaging Reverse displays the rear camera and returning to Drive restores the prior view. A tap selects Reverse, then W or ↑ operates the accelerator in that gear. Press **1** or select **Drive** to drive forward. Requesting the opposite gear while rolling applies the brakes and engages it at rest. P and N are available when stopped.

The overhead view keeps the vehicle centered with its nose pointing up, including while reversing. The compass shows geographic north. Zoom with the mouse wheel or the +/− buttons, and drag to orbit. Press B to return to the overhead view. V switches between the overhead view and a vehicle camera. Click a camera feed to expand it. The Navigation panel follows the vehicle and shows its street, heading, destination, remaining distance and estimated driving time. The blue arrow is your car and the flag is your destination. Select **Compare routes** to compare up to three distinct routes by distance, estimated time and main street. Selecting a route updates driving directions immediately. The simulator recalculates from the vehicle if you take a different street.

Use **Edit trip** to drive from your current position to Burnside Bridge, the Pearl District, Slabtown, Pioneer Square, Downtown Beaverton or Nike World Headquarters. Choosing a new starting point restarts the drive there. In the expanded map, use **Set map destination** to select a drivable street elsewhere in the mapped area. Drag to pan, zoom with the wheel or buttons, and use **My location** to follow the car.

## Experiments and training

Train and reload the original D1 maneuver policy on recordings with synchronized camera reconstruction. [Native D1 post-training](training/d1/README.md)

Open **Experiment** to choose the seed, endpoints, route, signal-clock offset, weather, population and camera budget. Save the configuration to JSON to repeat a run. The operator can pause, advance exactly one 60 Hz tick or select a speed from 0.5× to 16×. The display reports the achieved rate. The Atlas renderer, smaller images and fewer cameras reduce the work per observation.

For external training, a browser worker advances only when its trainer submits an action. The included Python client supports a hand-written policy, streamed JPEG/action datasets, Gymnasium environments and a CPU training example with resumable checkpoints. A worker pool lets a shared model collect camera observations in parallel. [Worker setup and examples](training/README.md)

### Navigation-only experiments

Set `onboard="navigation"` in the [worker client](training/README.md#drive-with-onboard-measurements) for speed limits and coarse turn directions without a preloaded itinerary. This mode powered the [Inkling experiments](training/inkling/README.md) and a separate series of D1 trials. Review their [initial comparison](docs/results/d1-halo-v1/README.md), [recovery attempts](docs/results/d1-halo-recovery/README.md) and [camera replays](docs/results/d1-halo-release/README.md). The full R850 drive above uses a preloaded itinerary.

## Burnside Bridge to Nike

The trip starts westbound on Burnside Bridge and ends on SW Murray Boulevard at the public approach to Nike’s Bowerman Drive entrance. The route map lists every street and ramp for each offered alternative. The corridor report compares the three itineraries with a second router and Portland’s regional street-centerline data. It includes geographic residuals, map dates and construction limitations. [Road-by-road report](public/data/nike-corridor.md) · [Ordered OpenStreetMap way and node manifest](public/data/nike-routes.json)

### R850 reference drive

[Run the local checkpoint](docs/r850.md#run-the-reference-driver) or [inspect the choices](docs/r850.md#all-16-maneuvers). The earlier V4 system completed the same route and traffic seed in 56:55. R850 took 37:26, a 34.2% reduction in simulated trip time. Both systems used trained components. The driver, perception and controller changed between runs.

The [timing audit](docs/results/d1-original-harness/local-nike-61583.json) records every kilometer and the 30-minute cutoff. The [stop analysis](docs/results/d1-original-harness/compulsory-yields.json) separates model decisions from mandatory holds. The [training notes](training/d1/README.md#local-nike-drive-on-013308) cover the earlier runs and the limits of this comparison.

### Earlier Halo V4 and stock D1 on the same simulator

On **0.13.148** with the same route, traffic seed 61583 and 98 initial participants, stock D1 stalled at **9.352 km**. A new Halo-trained maneuver adapter reached the Nike entrance at **14.428 km** in 56 min 54.8 s. Neither drive recorded a contact, a red-light crossing or off-road time. The guard constrained the baseline at its final stop. This single development route does not establish performance on unseen traffic. [Paired results](docs/results/d1-original-harness/halo-v4-61583.json) · [Training and replay](training/d1/README.md#halo-v4-on-the-matched-harness)

### Earlier locally trained D1 on traffic seed 61583

On version **0.13.148**, D1 with a locally trained maneuver head reached the Nike entrance in one continuous **14.43 km** drive. It took **56 min 54.8 s** in simulation with 98 traffic participants at departure, zero recorded ego contacts, zero red-light crossings and zero off-road time. The car entered the 10 m goal radius at 14.2 mph. The run ended there.

The model, turn planner and NPC passing behavior all changed since the earlier four attempts on this seed. This is a result for the combined system on a route used for debugging. [Training, limits and reproduction](training/d1/README.md#v4-recovery-on-traffic-seed-61583) · [Audited results](docs/results/d1-original-harness/nike-recovery-61583.json)

### Earlier D1 run on traffic seed 8421

Simulator **0.13.139** (commit `8f4446c`) ran `LiquidAI/d1-2B-MLX-4bit` from frame zero through arrival in one uninterrupted episode. The default moderate traffic preset started with 98 traffic participants. The seed was `8421` and the selected itinerary was route index `2`.

| Measurement | Observed result |
| --- | --- |
| Trip | 14.43 km (8.97 mi) in 1 h 1 min 39 s of simulated time |
| Speed | 8.7 mph average including stops, 39.9 mph peak |
| Ego contacts | 0 vehicle or obstacle collisions, 0 pedestrians hit, 0 cyclists hit |
| Signal crossings | 37 green, 1 amber, 0 red |
| Control | 18,496 consecutive decisions at 5 Hz across 221,950 physics ticks |
| Arrival | Entered the 10 m goal radius on SW Murray Boulevard at 16.3 mph |

The planner offered several feasible maneuvers on 13,052 decisions. D1 selected the maneuver on each of those. On the other 5,444 decisions, yielding was the only feasible action. The controller held or slowed the car and D1 classified the reason. These counts let researchers distinguish a model choice from a constraint imposed by the planner. The final frame measures arrival at the entrance approach. A curbside stop and parking would require separate completion criteria. [Run configuration and terminal state](docs/results/nike-0.13.139/run.json) · [Verified counts](docs/results/nike-0.13.139/verification.json)

### What the driver knew

```mermaid
flowchart TD
    cam["8 mounted RGB cameras"] --> scene["Reconstruct pavement, signals and road users"]
    imu["Wheel, steering, pedal and IMU readings at 60 Hz"] --> scene
    map["One-time map aligned to the starting pose"] --> scene
    scene --> plan["Check 3-second candidate paths against the estimated scene"]
    cam --> model["D1 sees camera tiles, a reconstructed overhead view and structured inputs"]
    scene --> model
    plan --> model
    model --> control["Track the chosen path with steering, pedals and gear"]
    control --> sim["Advance vehicle and traffic physics"]
    sim --> cam
    sim --> imu
    sim -.-> truth["Operator reference: true poses, signal state, contacts and arrival"]
    truth -.-> audit["Score the drive and draw the operator view"]
```

The departure map comes from the same road network that generates the simulated streets. It supplies the selected lane path, nearby roads, junctions, speed limits and mapped signal locations. During the drive, the harness estimates its position from wheel speed, inertial measurements and visible lane paint. SegFormer and YOLOX process the camera pixels. The harness uses those observations to estimate road users and read the light governing its approach. At frame 29,280 the simulator recorded a green light directly ahead while D1 received `unknown`. [Departure map](src/onboard-itinerary.js) · [Vehicle readings](src/vehicle-sensors.js) · [D1 inputs and commands](drivers/local_vision/direct_policy.py)

After initializing the map, the recorder passes only the camera JPEG and vehicle samples to the policy. Live world poses, authoritative signal phases and the operator's overhead image stay on the simulator and evaluation side. During development we used those references to diagnose errors. The JSONL includes evaluation fields (`operator` and `operatorReference`) alongside decisions, so training code should select policy inputs explicitly. The separate interactive **AI · cameras + instruments** mode also exposes simulator-derived GPS, traffic counts and front-object range. Results from that mode have a different input contract. [Recorder](scripts/nike-commute/record-model.py) · [Interactive sensor contract](drivers/local_vision/README.md#sensor-and-control-contract)

## Limits and next experiments

| What the evidence covers | What to test next |
| --- | --- |
| **Generalization.** The route and seed were used during development. One successful trip establishes that this configuration can finish. It gives no estimate of the success rate on unseen traffic. | Freeze the driver before testing new routes and seeds. Report completions, interventions, contacts per mile and time spent stopped, including failed trips. |
| **Pavement and map dependence.** Across 1,851 reference frames, pavement overlap (intersection over union) was **53.2%** from current camera pixels, **57.6%** with recent camera observations and **92.2%** for the pre-trip map. The map and scene share road geometry. | Evaluate on grades, worn markings and occluded junctions. Offset or withhold the lane map and measure both camera overlap and route completion. |
| **Traffic and signal estimates.** Nearby motor-vehicle precision was 78.6% and recall was 85.2%. Matched centers averaged 0.65 m of error, rising to 2.97 m for two-second position forecasts. The system read 505 of 524 approach signal samples correctly and reported 19 as unknown. | Break out misses by distance, occlusion and road-user type. Measure false clearance and unnecessary stops, particularly for turning vehicles, pedestrians and cyclists. |
| **Model contribution.** The planner filters candidate trajectories and the controller converts a choice into actuator commands. The measured completion belongs to the combined system. | Run a handwritten selector and D1 on the same frozen perception, candidate paths and scenarios. Compare arrival, contacts, delay and braking. |
| **Realism and timing.** Vehicle readings are synthesized from the physics state. Traffic behavior, signal timing and tire response are modeled. The 5 Hz decision interval is in simulation time. The exported video plays at 8×. | Introduce sensor bias, calibration drift, dropped frames and inference delays. Measure wall-clock throughput and compare camera and motion estimates with instrumented drives. Real-world safety remains unvalidated. |

The motor-vehicle scores cover a region from 2 m behind to 25 m ahead and within 11 m on either side of the ego vehicle. A match required centers within 3 m. [Full reconstruction audit and metric definitions](docs/results/nike-0.13.139/reconstruction.json)

## Record and inspect a drive

On an Apple Silicon Mac with the project dependencies, uv, Chrome and FFmpeg installed, run these commands from the repository root. Choose a fresh output filename.

```sh
node scripts/nike-commute/record.mjs /tmp/nike-drive.mp4
uv run scripts/nike-commute/audit-reconstruction.py /tmp/nike-drive.jsonl
```

The 8× movie shows all eight camera feeds, the reconstructed scene, the operator reference and the executed maneuver. The JSONL records model inputs, choices and applied controls. The camera ZIP and terminal result share the same filename stem. The recorder also supports short 2× comparisons from a saved drive. Add `--scripted` to run the separate 16× motor-traffic baseline. [Onboard model and input contract](drivers/local_vision/README.md#onboard-sensor-harness)

## Map and driving model

- Routing follows the directed street network, car-accessible lanes and unconditional turn restrictions with a single via node. Route estimates use modeled travel speeds and intersection delays. Vehicle physics run at 60 Hz. The simulated steering wheel turns 450° in each direction with a 14.5:1 steering ratio. Inner and outer front wheels take different angles in a turn. A geometric bicycle model handles parking and reverse. At speed, lateral tire forces and yaw inertia determine the turn. The ego, cars, vans and buses fit their chassis to pavement heights at their four tire positions. The camera mounts inherit pitch and bank. Grades, surface grip, and wet braking affect motion. These parameters represent a sedan.
- Studio adds Oregon aerial imagery, detailed storefronts and bridge structures, higher-resolution shadows, and a longer view distance. Atlas renders the same roads and vehicle state with simpler materials and a reduced scene. Driving settings include clear weather, rain, dusk, and traffic density.
- Moderate city traffic is the default. It targets 72 nearby cars, vans, and buses, with 19 pedestrians and 7 cyclists. Busy city traffic retains the 106-vehicle target. An experiment can set its own target population. Lane counts and road class determine local traffic demand. The simulator also seeds cars ahead on connected, same-direction lanes and replenishes them near the far edge of the active area. Drivers slow for other vehicles, signals, stop signs, and pedestrians at crossings. Traffic volumes are scenario settings. Pedestrians follow mapped sidewalks and crosswalks and check signals and approaching traffic before crossing. AI and manual drivers use the same controls.
- Mapped signalized intersections share a simulated phase clock across their approach lights, stop bars and pedestrian heads. Drivers stop on red, judge yellow by braking distance and clear the intersection before the conflicting approach gets green. Pedestrians start on the white walk symbol and finish crossing during the flashing orange hand. Signal timing is simulated locally.
- Leaving the road puts the car on the terrain with reduced traction. A bridge supports the car across its deck and walkways. At a shallow angle the car can slide along an intact railing and steer back, including in reverse. A hard outward impact can break a section. A car leaving a raised deck carries its momentum under gravity and can land on a lower road, strike the ground, or splash into mapped water and sink. Severe collisions, hard landings, and submersion end the drive with **WASTED**. Select **Restart drive** or press Enter to respawn at the route origin. In ordinary manual driving, **Return to road** moves a stopped car to a clear nearby lane and records an operator recovery in the same episode. **Restart nearby** starts a new drive near a wreck.
- The camera rig follows the legacy Model 3 layout with three forward cameras, two B-pillar cameras, two fender cameras, and one rear camera. Adjust mounting position, yaw, pitch, and horizontal field of view in `src/rig.js`. Optical distortion, factory calibration, FSD behavior, tire deformation, and crash deformation are outside the model. Building facades and landmarks approximate their real locations. The simulation omits time-dependent and via-way turn restrictions, streetcar timetables, construction, and live road conditions. [Tesla camera layout](https://www.tesla.com/ownersmanual/2017_2023_model3/en_us/GUID-682FF4A7-D083-4C95-925A-5EE3752F4865.html) · [Map and imagery sources](public/data/SOURCES.md)

## Local visual autopilot

The local camera-only driver checks the forward path for pedestrians and cyclists, tracks visible lane paint and yields before resuming. It can also check the rear view and reverse out of a blockage. [Run the camera-only policy](drivers/local_vision/README.md#camera-only-experiment-driver).

On an Apple Silicon Mac, select **AI · cameras + instruments** in the AI driver panel to use the local d1-2B driver. It reads all eight mounted cameras together with the vehicle instruments and navigation, then sends steering and pedal commands back to the live simulator. [Run the local driver and record a demo](drivers/local_vision/README.md).

## Camera-only AI driver

Open **AI driver**, choose **AI · cameras only**, and select **Apply**. Keep the operator page open to run the simulation and renderer. Run an external driver in a process or container isolated from the operator browser and filesystem. Give it only the driver URL and token. HTTP requests require `Authorization: Bearer <driver token>`. The default listeners use loopback. When connecting a remote driver, forward only the driver port.

| Method | Endpoint | Response or example request |
| --- | --- | --- |
| GET | `/v1/cameras` | Sensor IDs, mounting positions, and horizontal fields of view |
| GET | `/v1/observation` | Eight synchronized 640×360 JPEGs, episode ID, frame number, and simulation time |
| GET | `/v1/observation?cameras=front-main,rear` | Frames from the requested vehicle cameras |
| GET | `/v1/telemetry` | Optional vehicle speed, handwheel and front-wheel angles, yaw rate, pedals, gear, odometer, damage (0–1), and disabled state |
| POST | `/v1/control` | `{"throttle":0.2,"brake":0,"steer":-0.1,"gear":"D","holdMs":800}` |

Steering commands specify a handwheel position from −1 (full left) to +1 (full right). The rack takes time to reach the commanded position. Pedals range from 0 to 1. The optional turn signal accepts `off`, `left`, `right`, or `hazard`. Commands last 800 ms by default, up to two seconds. The vehicle brakes when a command expires. Observations exclude speed, map data, actor lists, and the overhead view. The simulation advances between commands and rejects control while paused or disabled.

Copy the driver token from **AI driver** into the `WESTWARD_AGENT_TOKEN` environment variable. The example saves eight camera frames and sends a brake command.

```sh
python3 examples/driver.py --output /tmp/westward-frames
```

The hosted simulator also supports browser policies. Under **AI driver**, select **Choose policy file (.js)** and then **Apply**. The JavaScript worker runs in a separate-origin sandbox with network access blocked. Receive `{episodeId,frame,time,cameras}` through `self.onmessage` and reply using `self.postMessage({steer,throttle,brake})`. [Example braking policy](public/brake-policy.js)

## Pedestrian incident labels

**Road user safety** counts distinct pedestrians and cyclists hit by the ego vehicle, knockdowns, rider dismounts and fatalities. A light brush can cause a stumble or a bicycle wobble. On a knockdown, the person’s limbs bend and land independently. The bicycle separates and can tip, slide or be pushed again. These are synthetic training labels without clinical calibration. Fallen pedestrians stay down while present in the scene. Continuous overlap counts once. After separation, a new contact with the same person generates another event.

**Export JSON** on the hosted or local operator page downloads episodes and their incident events. Browser storage retains labels across restarts and reloads on the same origin, subject to browser storage availability. Each event identifies the vehicle, person, episode, physics frame and simulation time. Cyclist events use `vehicle_cyclist_contact`, carry distinct `riderId` and `bicycleId` values, and set `dismounted` on separation. Pedestrian events retain `pedestrianId`. It includes impact and relative speed in m/s, outcome and whether this contact caused a new knockdown or fatality. Ego contacts also include the drive mode, steering wheel angle and pedal inputs. Motor-traffic contacts are logged under the NPC vehicle ID.

For online training with the local server, give the training process an operator bearer token and poll `GET /operator/training` on the operator port. Pin the episode with `?episode=<episodeId>&after=<last event id>`. The response includes cumulative ego counts and up to 250 events ordered by ID. Pass `nextAfter` to get the next page. Save camera observations separately and match events by episode and physics frame (or by the interval between observations). The driving policy receives mounted-camera images and synchronization metadata. Labels and the overhead view stay on the operator side.

## Control individual actors

On the operator port, use `GET /operator/actors` to read actor IDs, speeds, and signals. After a knockdown, `person.joints` contains world-space joint positions in meters as [x, y, z]. A separated bicycle exposes its wheel hubs, right grip, and resting state. Send an intent such as `{"id":"npc-7","pace":0.6,"turn":"right","seconds":4}` to `POST /operator/intent`. Requests require the operator cookie or an operator bearer token. An external LLM service can send intents to individual actors through this API. In the simulator, use `sim.setActorPolicy(id, async state => intent)`. Actors resume their default behavior when an intent expires. Restarting a session reassigns actor IDs. Bring your own model provider or weights.
