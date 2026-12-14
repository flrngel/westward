# Local visual driver

The local driving policies run on Apple Silicon. The Nike recorder and the onboard training worker share the perception, planning and control pipeline described below. The camera-only and instrumented benchmark clients have their own policies.

## Onboard sensor harness

Every 0.2 simulated seconds, the policy reconstructs a metric road scene, tests possible three-second motions and sends steering, pedal and gear commands to the vehicle.

| Stage | Inputs and outputs |
| --- | --- |
| Observe | Eight synchronized RGB cameras, fixed camera calibration, signed wheel speed, gear, steering rack, pedals, pitch and body IMU. Wheel speed and yaw are integrated against the static pre-trip itinerary. |
| Reconstruct the road | SegFormer-B0 labels the surfaces in each camera. Ground projection fuses the labels at 0.30 m per cell. Paint measurements and stripe groups identify lane boundaries and crosswalks. Sidewalk, occluded and unseen cells have distinct labels. Wheel/IMU motion aligns four seconds of observed paint and curb evidence with the mapped road. A visible lane boundary carries its source. A missing boundary falls back to the mapped lane. Street names, lane counts, neighboring carriageways and side streets come from the static departure map. The pre-trip lane polyline locates the route carriageway at splits. Visible road colors come from the calibrated RGB cameras. Each branch records how much road the cameras currently support. |
| Reconstruct signals | Match lit lenses and inactive sockets across the front and pillar views. Each overhead head carries camera boxes, a phase and an ego-relative position estimated using its angular elevation and a nominal mounting height. Project each head against the approach direction and stop line on the static itinerary. Ambiguous and unseen phases remain unknown. For unknown, red and stoppable amber phases the approach_stop maneuver recalculates its braking speed along the predicted path and checks the front bumper against the bar. When multiple readings witness green changing to amber inside the service braking distance, a short time to the line permits D1 to consider continuing. After the front bumper crosses on a permissive indication, the model retains the crossing context until the rear clears the estimated far side. |
| Reconstruct traffic | YOLOX detections and recent tracks are linked between views and across time using wheel/IMU motion. Where multiple cameras see a vehicle, the estimator projects candidate 3D bodies into their boxes and checks their silhouettes. Repeated edge-filling side-camera observations mark unmeasurable flank clearance. The planner checks steering-induced front and rear corner swing there. The estimator compares visible bumper lamps and clips the hypothesized body at camera seams. It fits a local height offset on grades. Track motion and visible edges also inform the footprint. After a lane change, the camera map, lane centre and actor relations all follow the selected travel lane. Each actor has an estimated relation to that lane or crosswalk and a constant-velocity forecast at one, two and three seconds when enough observations exist. Orientation and velocity may be unknown. |
| Check possible maneuvers | The planner projects the ego footprint at quarter-second intervals. It checks lane boundaries, visible pavement, signal constraints and time-aligned actor footprints. It can propose proceeding, following, creeping, easing within the lane, yielding and, for a sustained stationary obstruction, a short reverse with verified rear space. A walking-speed pass beside a stationary vehicle requires continuous visible pavement under both tire tracks and 0.20 m of lateral clearance from the observed side of the vehicle. Its evidence is logged in `verifiedFlanks`. The log preserves each rejected proposal and its reason. |
| Choose and control | LiquidAI D1-2B receives the camera sheet, reconstructed overhead image, road relationships, the matched signal, traffic conflicts and the speed and three-second endpoint of each feasible path. When several paths are feasible, the controller applies D1’s returned maneuver directly. D1 receives the visible reverse distance and the time spent blocked when a reverse path is available. If only yielding is feasible, the controller applies it immediately and records the constraint. D1 can choose again when another path becomes feasible. The controller tracks the selected trajectory and target speed. The film shows the D1 preference, executed action and an operator-only reference next to the camera estimate at the same exposure and scale. The recorder samples reference geometry into the separate operatorReference field. A standalone evaluator replays a continuous recording with node scripts/nike-commute/reconstruction-reference.mjs DRIVE.jsonl FRAME [FRAME ...] and verifies the applied motion before emitting each reference. Run `uv run scripts/nike-commute/audit-reconstruction.py DRIVE.jsonl` to score all synchronized samples in a recording, including missed and extra motor-vehicle observations. |

The camera estimate associates vehicles across overlapping lenses by projecting their detections and fitted bodies back into the images. Separate detections in a single exposure of one camera remain distinct. Wheel and IMU motion carry short-lived tracks between exposures. The display distinguishes live pavement, recently observed pavement and mapped road. It retains up to eight static camera observations over four seconds. A hidden road cell requires at least two observations. An observed sidewalk band cuts off historical road fill on its far side. The planner still uses the current exposure to check visible clearance.

The reconstruction audit reports three pavement overlap scores. `cameraPavement.live.iou` uses current camera pixels. `withRecentObservations.iou` adds camera observations aligned by wheel and IMU motion. `pretripMapPavementIoU` scores the departure map, also available under the historical field `roadIoU`. Each score divides the area shared with the operator's pavement by the combined area covered by either source. The operator reference is read only by the evaluator.

For traffic prediction, the tracker measures displacement across recent odometry-aligned exposures with a common camera. Switching focal lengths can bias range, so the tracker compares body centres from matching views or ground contacts from overlapping views. For a moving vehicle clipped by the image border, the estimated travel direction can resolve an ambiguous heading when it also fits every observed silhouette. Live road pixels inside a predicted vehicle's wheelbase can retire a stale track. A straight-ahead proposal records faster vehicles approaching from behind separately from obstacles that it would drive into. Changing lanes still checks rear traffic. Overtaking requires sustained evidence of a slow vehicle in the travel lane. If a gap closes before the ego crosses over, D1 can choose a checked path back into its original lane. The controller follows the selected path while braking and uses the planner's service deceleration for ordinary stops.

A forward detection larger than a plausible pedestrian can be reclassified as stationary vegetation when the other two calibrated focal lengths both identify foliage at the same bearing. It remains an obstacle in the scene with uncertain ground range.

The [Autoware traffic-light fusion design](https://autowarefoundation.github.io/autoware_universe/pr-13585/perception/autoware_traffic_light_multi_camera_fusion/) also distinguishes multi-camera observations from the signal group governing an approach. This harness estimates the head locations directly from RGB.

The reconstruction assumes a locally flat road for projection. Occlusion, steep grades, simulated textures and dead-reckoning drift can affect the inferred space. Predictions extrapolate observed motion. A stationary actor's intention remains unknown. The architecture follows the perception–prediction–planning decomposition used in driving research and the distinction between drivable area and candidate paths used in Autoware. [Planning-oriented autonomous driving](https://openaccess.thecvf.com/content/CVPR2023/html/Hu_Planning-Oriented_Autonomous_Driving_CVPR_2023_paper.html) · [Autoware drivable-area discussion](https://github.com/orgs/autowarefoundation/discussions/2851)

The recorder and onboard model worker check the macOS memory-pressure signal before loading the model and between decisions. A warning or critical signal releases the recorder process and its browser. The lightweight supervisor waits for normal pressure and restores the same drive. It also requests release if the recorder process tree reaches a 7 GiB macOS physical footprint. Direct comparison runs also check the 7 GiB budget. The training worker exits on host pressure. The MLX reusable cache is limited to 128 MiB and its allocator target is 4 GiB. Other processes, browser resources and live model tensors also use system memory.

To continue an interrupted recording, run `node scripts/nike-commute/record.mjs next.mp4 --resume-from interrupted.mp4`. Keep the original MP4, JSONL, result JSON and camera ZIP together. The recorder verifies archived camera hashes, rebuilds perception history and checks the physics after replaying the accepted controls. The delivered video and log include the original drive prefix once.

To compare a policy at a recorded junction, start a local Vite server and run the example below. The source drive must include the specified decision boundary and have its JSONL and camera ZIP beside the MP4. The recorder replays the previously applied controls, checks the resulting physics, integrates instrument readings and warms up tracking on the last three seconds of camera frames. The new clip contains the comparison interval at 2×.

```sh
uv run --python 3.12 scripts/nike-commute/record-model.py junction.mp4 --branch-from drive.mp4 --start-frame 25200 --seconds 32
```

Each JSONL row includes the structured observation and the D1 request when queried (`modelInput` and `modelQuery`), model answers, the hashes of the raw camera sheet and composite model image, the complete reconstructed grid and timed proposals (`roadScene`), sensor samples and the applied command. The temporal harness checks sensors, feasible paths and control every 200 ms. D1 renews a maneuver when the feasible set, controlling light, relevant hazards or other material evidence changes. A stable moving intent expires after 0.8 s and a stable low-speed intent after 3 s. A forced hold applies immediately. The receipt records actual model calls, continued maneuvers and forced holds. The reconstructed view uses track evidence in odometry coordinates, including camera fit, range and observation age. Raw sensor geometry still reaches the safety checks on every exposure. Runtime simulator truth and the operator map stay on the evaluation side. Set `HF_HUB_OFFLINE=1` after downloading the pinned checkpoints. [SegFormer checkpoint](https://huggingface.co/Xenova/segformer-b0-finetuned-cityscapes-1024-1024) · [YOLOX checkpoint](https://huggingface.co/opencv/object_detection_yolox) · [D1 checkpoint](https://huggingface.co/LiquidAI/d1-2B-MLX-4bit)

## Camera-only experiment driver

Start a local browser worker using the [worker setup](../../training/README.md), then run:

```sh
uv run --python 3.12 drivers/local_vision/camera_driver.py /tmp/westward-workers.json --seed 8421 --ticks 2400 --max-mph 30
```

The policy makes a decision every 12 physics ticks (0.2 simulated seconds). D1-2B reads four exterior cameras, checks a crop of the ego lane for open pavement or a lead vehicle, and checks the larger forward image for pedestrians and cyclists. The wide view can request a stop independently. Marks on that image project the width of the driving path from the camera mount geometry. A second check looks for objects within braking distance. The controller uses visible lane paint to steer and tracks movement of road texture across the cameras to regulate speed. When it yields, it waits for sustained clearance before accelerating. These checks use RGB pixels, known camera calibration, simulation time and previously issued controls.

Set `--max-mph` to the appropriate ceiling for the scenario (default 30 mph). The camera-only policy has no speed-sign reader. It estimates bumper clearance and relative speed from successive images, accelerates on clear straight lanes, and reduces its target in bends, near people, or when lane markings disappear. The detector looks up to 50 m ahead. The cruise target is bounded by the distance needed to stop within that range.

The JSONL output includes the lane-crop decision, the wide-view decision (`widePace`), estimated speed and target in mph, estimated lead speed, visual gap, braking reason and accepted command interval. The machine-facing speed fields ending in `Mps` use metres per second. Range and speed estimates assume a locally flat road. Weak road texture, occlusion and missing markings can reduce their accuracy.

If forward throttle produces stationary road features in both the front and rear views for three seconds, the controller can inspect the rear camera and briefly reverse. It checks for clearance before moving forward again. The instrumented driver also supports this reverse recovery.

To reproduce the pedestrian regression, start `npm run dev` and run the command below from the repository root. The virtual pedestrian enters the lane, pauses in front of the car and then continues across. The check requires the car to stop, hold while the lane is occupied, and move again after clearance. It uses the simulator's pedestrian contact counter for evaluation.

```sh
uv run --python 3.12 scripts/check-camera-crossing.py
```

On the 40-second Burnside-to-Nike city run (seed 8421, Studio, 640-pixel cameras), version 0.10.1 recorded three collisions and 97.2 m of route progress. Version 0.10.2 recorded zero collisions and 184.1 m. Both runs had zero pedestrian contacts. In the separate 12-second paused-crossing regression, 0.10.1 knocked down the pedestrian; 0.10.2 remained stopped while the person paused, then resumed with zero contacts. These are simulated encounters with a fixed seed.

## Urban cruise benchmark

The original camera controller capped open-road cruise at 11.2 mph and treated visual obstacle range as a single-frame measurement. The new controller uses a 2.2-second following target at urban speeds and four seconds for cruise targets over 30 mph. It also evaluates whether there is room to brake if the vehicle ahead stops. These choices draw on Oregon's following-distance guidance and car-following research that models both gap and closing speed. Openpilot users also describe late braking and slow queue departures as separate problems worth observing. [Oregon Driver Manual](https://www.oregon.gov/odot/dmv/pages/online_manual/study-section_2.aspx) · [Enhanced Intelligent Driver Model](https://arxiv.org/abs/0912.3613) · [openpilot field report](https://github.com/commaai/openpilot/issues/523)

The 36-second Burnside Bridge recording starts from the same westbound lane, with seed 8421, 132 actors and a scenario ceiling of 30 mph. The table uses the simulator measurements at the end of each 0.2-second control interval.

| Measurement | 0.11.1 | 0.12.0 |
|---|---:|---:|
| Peak vehicle speed | 12.9 mph | 29.9 mph |
| Time to travel 100 m (328 ft) | 26.4 s | 15.6 s |
| Total distance | 332 ft | 369 ft |
| Collisions / pedestrians hit | 0 / 0 | 0 / 0 |
| Model choices, proceed / follow | 180 / 0 | 35 / 145 |

The car finished stopped behind traffic. This test covers the bridge approach and queue. To reproduce the recording, start `npm run dev` and run:

```sh
uv run --python 3.12 scripts/record-burnside-drive.py /tmp/westward-bridge-run
uv run --python 3.12 drivers/local_vision/render_burnside.py /tmp/westward-bridge-run /tmp/westward-bridge-run.mp4
```

The current recorder uses the City preset and saves the actual vehicle count with each frame. Its operator panel uses the simulator’s street map, local traffic positions and destination bearing. The driving policy receives mounted camera images and the simulation clock.

## Drive

Use an Apple Silicon Mac with uv, Node.js 22.12 or newer, and a WebGL 2 browser. From the repository root:

```sh
npm ci
npm run build
npm start
```

1. Open the operator link printed by the server. Choose **AI driver → AI · cameras + instruments → Apply**. Start in Drive. The first integration scenario is the default westbound Burnside Bridge route.
2. Open **AI driver** again and click **Copy driver token**. In a second terminal at the repository root, run:

```sh
WESTWARD_AGENT_TOKEN="$(pbpaste)" uv run --python 3.12 drivers/local_vision/drive.py
```

The first run downloads the pinned weights. Later runs can use the Hugging Face cache with `HF_HUB_OFFLINE=1`. Keep the simulator tab open. The first inference warms the model before control starts. Ctrl-C stops the driver and requests braking. The simulator also brakes when its 800 ms command expires. `--url` selects a different driver listener. `--max-mph` sets the cruise ceiling, default 30 mph. This instrumented mode also applies the current street limit from navigation.

## Record and replay

Choose a new directory for each run. A 50-second recording creates a JPEG from each camera for every accepted decision and a line of JSON joining that observation to the command, server receipt, probabilities, elapsed time and any brake override. The reference recording uses the operator's overhead camera as an optional inset. That camera is available only to the human operator.

```sh
WESTWARD_AGENT_TOKEN="$(pbpaste)" uv run --python 3.12 drivers/local_vision/drive.py \
  --seconds 50 --record /tmp/westward-drive
uv run --python 3.12 drivers/local_vision/render_demo.py \
  /tmp/westward-drive /tmp/westward-drive.mp4
```

The renderer uses FFmpeg on the system path. Playback follows command acceptance times. Without an operator recording, the inset shows the GPS route preview supplied to the model. The supplied demo staged a traffic queue by temporarily holding surrounding bridge vehicles through the operator's existing actor-intent API. The ego car received all its motion commands from the driver process.

## Sensor and control contract

| Input | Data used at decision time |
|---|---|
| Cameras | All eight synchronized exterior cameras. The compact HTTP profile captures the main camera at 640×360 and the other seven at 320×180. A single model input contains a 288×160 front view and seven named 144×80 tiles. The rig endpoint supplies the ordering; the recorder saves the full mount positions, angles and FOV in `rig.json`. |
| Vehicle | Frame and time, speed, estimated acceleration, measured steering wheel and front wheel angles, normalized steer, yaw rate, lateral and vertical speed, pitch, roll, roll rate, GPS position, altitude, heading, both pedals, gear, indicators, odometer, road contact state, collisions, damage and disabled state. The sensor packet also gives the wheelbase, steering ratio and steering lock used by the simulator. |
| Navigation | Origin, destination, current street and limit, route availability, remaining distance, arrival, next maneuver and three mapped lane points roughly 8, 18 and 35 m ahead in vehicle coordinates. |
| Surroundings | Weather, traffic setting and counts by type, plus a simulated nearest-object reading in the front bumper corridor out to 35 m. The reading estimates gap and object speed from nearby simulated actors at vehicle height. It has no occlusion model. |

`GET /v1/sensors` returns all full-size cameras and instruments from the same simulation tick. The local driver requests `?profile=compact`. The operator explicitly enables this endpoint with the instrumented mode. The existing camera-only HTTP observation and browser policy keep their existing inputs. Driver code uses only the driver listener. Operator training labels and overhead imagery are outside the inference path.

For forward driving the model chooses **drive, follow or stop**, plus **center, ease left or ease right**. The controller tracks the corresponding lane point with the steering geometry from the simulator, compensates for road slope, and limits speed through bends. Leaving the road, losing route guidance, arriving, an unexpected gear, or insufficient front clearance can trigger a brake override during forward driving, recorded in `guard`. An instrumented command must include the latest unused `sampleId` and arrive within 800 ms of capture. Changing the route or driving mode, or restarting the session, invalidates outstanding samples. The log's `episodeId` and frame numbers can be joined to operator-side safety records.

The integration points are [the local model and controller](drive.py), [the simulator instruments](../../src/driver-instruments.js) and [the HTTP bridge](../../server/start.js). [Official checkpoint and model interface](https://huggingface.co/LiquidAI/d1-2B-MLX-4bit).
