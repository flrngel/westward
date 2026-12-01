# Westward Driving Lab

Drive between downtown Portland and Beaverton in a web-based 3D simulator, or connect an AI driver that uses the vehicle cameras.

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

Open **Experiment** to choose the seed, endpoints, route, signal-clock offset, weather, population and camera budget. Save the configuration to JSON to repeat a run. The operator can pause, advance exactly one 60 Hz tick or select a speed from 0.5× to 16×. The display reports the achieved rate. The Atlas renderer, smaller images and fewer cameras reduce the work per observation.

For external training, a browser worker advances only when its trainer submits an action. The included Python client supports a hand-written policy, streamed JPEG/action datasets, Gymnasium environments and a CPU training example with resumable checkpoints. A worker pool lets a shared model collect camera observations in parallel. [Worker setup and examples](training/README.md)

## Burnside Bridge to Nike

The trip starts westbound on Burnside Bridge and ends on SW Murray Boulevard at the public approach to Nike’s Bowerman Drive entrance. The route map lists every street and ramp for each offered alternative. The corridor report compares the three itineraries with a second router and Portland’s regional street-centerline data. It includes geographic residuals, map dates and construction limitations. [Road-by-road report](public/data/nike-corridor.md) · [Ordered OpenStreetMap way and node manifest](public/data/nike-routes.json)

Record an onboard-model drive with `node scripts/nike-commute/record.mjs /path/to/drive.mp4` on an Apple Silicon Mac with uv, Chrome and FFmpeg. Eight mounted cameras feed SegFormer road-surface segmentation and YOLOX traffic detection. Camera geometry, wheel/IMU odometry and a pre-trip map place lanes, crosswalks, junction arms and moving road users in a common vehicle frame. Every 0.2 simulated seconds a planner checks candidate trajectories against that scene. LiquidAI D1-2B scores feasible maneuvers and the steering and pedal controller executes the selection. The 8× movie shows the windshield, seven additional cameras, the reconstructed road, model preference and executed maneuver. The JSONL, camera-input ZIP and result JSON share its filename stem. The recorder also supports short 2× comparisons from a saved drive. Add `--scripted` to select the separate 16× motor-traffic baseline. [Onboard model and input contract](drivers/local_vision/README.md#onboard-sensor-harness)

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
