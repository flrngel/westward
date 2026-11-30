# Local visual driver

This Apple Silicon driver uses the official 1.35 GB Liquid AI d1-2B MLX 4-bit checkpoint. In each cycle it reads the simulator, asks the model for a pace and a path within the lane, and sends the resulting steering, throttle, brake and turn signal to the live vehicle.

## Camera-only experiment driver

Start a local browser worker using the [worker setup](../../training/README.md), then run:

```sh
uv run --python 3.12 drivers/local_vision/camera_driver.py /tmp/westward-workers.json --seed 8421 --ticks 2400
```

Each half-second the model sees front, left, rear and right cameras. The driver logs the forward decision, recovery checks, accepted frame interval and actual command. When sustained forward throttle produces stationary road features in both the front and rear cameras for three simulated seconds, it queries the front view about waiting for traffic and checks immediate space behind the car. A clear rear view can authorize a short straight reverse. The driver rechecks behind it during the maneuver, brakes and requests Drive at the end. It rechecks the way out before applying forward throttle. A side maneuver also requires clearance in the corresponding side camera. The same recovery controller is available to the instrumented driver. Vision classifications can be wrong.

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

The first run downloads the pinned weights. Later runs can use the Hugging Face cache with `HF_HUB_OFFLINE=1`. Keep the simulator tab open. The first inference warms the model before control starts. Ctrl-C stops the driver and requests braking. The simulator also brakes when its 800 ms command expires. `--url` selects a different driver listener. `--max-kph` sets the target speed ceiling, default 15 km/h.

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
