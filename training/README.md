# Train a driving policy

The trainer supplies an action, advances a fixed number of 60 Hz physics ticks and receives the resulting camera images. Inference or optimization can take as long as needed between actions. Each worker owns an independent simulator, episode, traffic population and camera renderer.

## Run one worker

From the repository root, run these commands on a machine with Chrome. The worker launcher prints its manifest path. Treat the manifest as a credential and keep it outside the repository.

```sh
npm ci
npm run build
npm run workers -- --count 1 --manifest /tmp/westward-workers.json
```

Keep the launcher running. In a second terminal, run a hand-written controller with a 10-second simulated horizon.

```sh
uv run training/handwritten.py /tmp/westward-workers.json --seed 17 --ticks 600
```

Add `--record /tmp/westward-rollout-01` to write one episode into a new directory. The recorder streams JPEGs and a JSONL row for the reset and each accepted action. Each row identifies its previous frame, resulting frame, image paths, reward, end flags and scenario metadata. A trainer can reuse `Recording` for any single-episode policy.

Edit `policy(cameras)` to change its behavior. This example estimates a lane center from bright paint and slows when both boundaries disappear. It illustrates the camera-to-action interface. A navigation or traffic-compliance policy needs additional logic.

## Drive with onboard measurements

For ordinary navigation, set `onboard="navigation"` and pass only `row.observation`, `row.instruments` and `row.navigation` to the policy. Navigation contains the current speed limit and the next turn with its distance rounded to 25 m. Lane geometry, precise position, mapped controls and surrounding vehicles are unavailable through these fields. Use `row.info` and rewards for scoring. [Local Mini driver, dataset and model comparison](inkling/README.md)

Set `onboard=True` on reset to receive a static itinerary at reset and a list of quantized vehicle instrument readings on each transition. The first list holds a stationary sample; subsequent lists contain one sample per accepted physics tick. The default pixel-only observation is unchanged. Give the policy the camera frames, instrument samples and initial itinerary. Keep `row.info` and the reward on the evaluator side.

Run the local sensor-fusion policy on a worker with `uv run --python 3.12 drivers/local_vision/onboard_worker.py /tmp/westward-workers.json --ticks 600`. It passes the reconstructed scene and mounted cameras into D1-2B and prints each decision and command as JSON. The full film uses the same policy. [Sensor fields and uncertainties](../drivers/local_vision/README.md#onboard-sensor-harness)

## Train model weights

The example below fits a linear policy and value function on CPU using downsampled front-camera RGB. Workers contribute one transition apiece to each gradient update. It writes the actual trained weights to a compressed NumPy checkpoint and reports the change in policy weights.

```sh
uv run training/train_pixels.py /tmp/westward-workers.json \
  --updates 32 --horizon 600 --output /tmp/westward-policy.npz
```

For another run, `--init /tmp/westward-policy.npz` loads the weights. Select a new `--output` path. Set `--seed` for reproducible action sampling and scenario initialization. The seed sequence advances independently on each worker. This small baseline demonstrates optimization and checkpoint loading. Route completion or convergence requires a separate evaluation.

For batched inference, launch a pool with `--count 2` or another count that fits available CPU, GPU and memory. Use the resulting manifest in the same training command. The client sends concurrent HTTP requests to independent workers and combines their results in worker order. `--workers 1` restricts the trainer to a single listed worker. Larger trainers can replace the NumPy model with a shared accelerator-backed policy, batch the camera dictionaries, and fan actions back to their original workers. A remote trainer can use a private tunnel to each operator listener; the manifest URLs must be reachable from the trainer.

## Develop a training loop

The HTTP client uses the Python standard library. `observation` maps camera names to JPEG bytes. The training process holds the operator credential. Give the policy only `transition.observation` and deliver scalar rewards and terminal flags to the optimizer. A policy running outside the trusted trainer should use the simulator's separate driver listener or sandboxed browser policy interface.

```python
from training.westward import Experiment, load_workers

env = Experiment(load_workers("/tmp/westward-workers.json")[0])
row = env.reset(seed=23, origin="burnside", destination="nike", density="rush",
                weather="rain", quality="atlas", width=320, maxTicks=3600,
                cameras=["front-main", "left-repeater", "right-repeater"])
while not (row.terminated or row.truncated):
    # Replace this example action with policy(row.observation).
    action = {"steer": 0.0, "throttle": 0.0, "brake": 1.0}
    row = env.step(action, ticks=6)
```

A six-tick action interval is 0.1 simulated seconds. Capture fewer cameras or choose a smaller width to reduce image readback, JPEG encoding, transfer and policy inference costs. Each held action spans one to 600 ticks, stopping early when the episode ends. A long hold also lengthens the interval in which the policy cannot react. The client validates the episode ID, returned frame interval and camera set. After a dropped connection, call `env.retry_pending()` on the same client before issuing another action. The retry carries the identical request ID and action.

### Scenario and feedback

| Option | Values |
| --- | --- |
| Episode | Unsigned 32-bit seed, named origin and destination, available route index 0–2, horizon 1–216000 ticks |
| Traffic and weather | Empty, quiet, city or rush traffic. Clear, rain or dusk lighting and weather |
| Population override | Optional `population` object with target counts for `vehicles` (0–180), `pedestrians` (0–60), and `bicycles` (0–24). Spawning uses eligible nearby lanes and crossings. |
| Signal clock | `signalOffset` from 0 to 3600 seconds sets the phase at episode start |
| Render budget | Atlas or Studio. Choose 1–8 mounted cameras at width 160, 320 or 640, each with a 16:9 aspect ratio |
| Action | Steer from −1 to 1, throttle and brake from 0 to 1, optional gear and indicator, 1–600 physics ticks |
| End of episode | Arrival or vehicle disablement terminates the episode. Reaching its tick budget truncates it |

The default step reward starts with signed on-route progress in metres, bounded by actual travel during each tick. A new vehicle collision subtracts 10 and a new contact with a pedestrian or cyclist subtracts 50. Arrival adds 100 and disablement subtracts 100. The trainer can build alternative rewards from transition feedback and the existing operator safety export. Use `info["ticks"]` for the actual action duration and `info["scenario"]` to record the resolved configuration. Preserve each transition's episode ID, frame and time if writing a training dataset.

### Raw HTTP and scripted actors

Read `GET /operator/experiment/spec` on the local operator listener for the protocol version, simulator version, camera names, scenario limits, controls and default reward coefficients. Send the operator bearer token with each request. `POST /operator/experiment/reset` accepts a scenario plus a UUID `requestId`. `POST /operator/experiment/step` accepts a new UUID, the current `episodeId` and `expectedFrame`, an action and the number of ticks. A repeated identical latest request returns its original result. A stale frame is rejected. Each response includes the accepted frame, simulation time, mounted-camera JPEGs and trainer feedback including the source map timestamp.

For controlled encounters, the trainer can read `GET /operator/actors` and pass `intents=[{"id": actor_id, "turn": "left", "pace": 0.7, "seconds": 5}]` to `env.step(...)`. Set up to 64 intents per action. Pace accepts 0–1.35 and duration accepts 0.2–15 simulated seconds. A turn requests an available legal direction. Targets are validated before physics advances. Keep actor lists, navigation and rewards within the trusted trainer. The driving policy receives its selected mounted-camera images.

### Gymnasium

Install `gymnasium`, `numpy` and `Pillow` in the trainer environment. From the repository root, import the adapter below. Camera observations are a Gymnasium `Dict` of unsigned-byte RGB arrays in height, width, channel order. Actions have two normalized components, steering and longitudinal demand. Positive demand applies throttle and negative demand applies the brake.

```python
from training.westward import load_workers
from training.gym_env import WestwardEnv

env = WestwardEnv(load_workers("/tmp/westward-workers.json")[0],
                  cameras=("front-main",), width=160, ticks=6, maxTicks=1800)
images, info = env.reset(seed=23)
images, reward, terminated, truncated, info = env.step([0.0, 0.2])
env.close()
```

For policies that shift gears, construct `WestwardEnv(..., gear_control=True)` and submit `{"control": [steer, demand], "gear": 1}` for Reverse or `0` for Drive. Positive demand applies the accelerator in the selected direction. The simulator brakes before changing direction. The trainer feedback includes engaged `gear` and signed `speedMps`.

A larger training stack can wrap one `WestwardEnv` per manifest entry with Gymnasium's `AsyncVectorEnv`. Construct vector environments under `if __name__ == "__main__"` when the platform uses spawn. Each action maps to the same worker that produced its input image. Store its final camera observation before resetting. A time limit can bootstrap from the final observation, while a genuine terminal state ends the return. The bundled CPU trainer implements that distinction. [Gymnasium environment API](https://gymnasium.farama.org/api/env/) · [Gymnasium vector environments](https://gymnasium.farama.org/api/vector/)

### Research basis

CARLA's research platform supports configurable sensors, scenes and multiple policy families. Its synchronous fixed-time-step design lets an external controller set the cadence. The CARLA sensor-synchronization example associates sensors with physics frame IDs. A community report of intermittently missing frames illustrates why a learner should verify its observation bundle. Westward exposes a reset and an atomic action/step transaction, allows a deliberate choice of camera budget and checks frame progression in the client. [CARLA paper](https://arxiv.org/abs/1711.03938) · [CARLA time-step documentation](https://carla.readthedocs.io/en/latest/adv_synchrony_timestep/) · [CARLA synchronization example](https://github.com/carla-simulator/carla/blob/ue58-dev/PythonAPI/examples/sensor_synchronization.py) · [CARLA issue 9399](https://github.com/carla-simulator/carla/issues/9399)
