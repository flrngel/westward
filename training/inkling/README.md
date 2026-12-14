# Train and evaluate a local Inkling 2 Mini driver

The current dataset pairs eight mounted cameras with vehicle instruments and turn-by-turn navigation. A local Mini predicts one maneuver and one steering-rack target together at 5 Hz of simulated time. The same controller translates Mini and D1 decisions into steering, gear, throttle and brake. It logs interventions from the camera-estimated stop and following-distance limits. The model and the controller can be evaluated separately.

## What the model sees

| Input | Origin |
| --- | --- |
| Current surround image, previous front images at 0.4 s and 0.8 s | Actual rendered camera JPEGs. Missing history stays blank. |
| Speed, steering rack, yaw rate, longitudinal acceleration, pitch, gear and pedals | Vehicle instrument samples at 60 Hz. |
| Speed limit, next turn direction and distance in 25 m increments | Ordinary navigation. The worker omits the detailed departure itinerary entirely. |
| Lane paint, nearby road users, traffic lights and facing STOP signs | RGB perception. Object range uses camera calibration. A STOP track uses multiple views or successive sightings and wheel travel as the sign leaves view. Signals can belong to another approach. |

The extractor rebuilds the observation from recorded JPEGs. The original D1 drive used a detailed map. Its executed controls can supervise the student, but its reconstructed map, lane candidates, route coordinates, signal locations and operator telemetry never enter the student prompt. The simulator supplies labels, episode selection and independent scoring. Runtime and training share the camera processing and prompt code. This is a research approximation of camera-based driving. Tesla's public manual describes the use of cameras and GPS with map data for traffic control recognition. [Tesla owner manual](https://www.tesla.com/ownersmanual/model3/en_us/GUID-A701F7DC-875C-4491-BC84-605A77EA152C.html)

## Dataset v2

| Examples | Train | Validation | Local test |
| --- | ---: | ---: | ---: |
| Maneuver and steering | 7,875 | 1,889 | 1,946 |
| Visible traffic control | 120 | 30 | 30 |
| Total | 7,995 | 1,919 | 1,976 |

The recorded Nike drive supplies 18,496 candidate time steps. Around changes in maneuver or braking, the sampler keeps eligible observations every 0.2 s for 0.6 s on each side. It samples stable cruise more sparsely and limits repeated stationary holds. Two geographic stretches per evaluation split are separated from training by 65 m buffers. Camera history resets at split boundaries. This remains a single archived traffic seed. Straight driving is common and the archive supplies no labeled reverse examples.

Twelve additional stop approaches are geographically separated from each other and the Nike route. A scripted instructor approached, stopped before the line, waited and advanced with empty cross streets. These demonstrations teach approach timing and a full stop. Occupied cross-street right-of-way needs separate demonstrations. The camera tracker confirmed all 12 signs at 17–34 m and recorded all 12 full stops. A matched exposure with sign faces hidden produced zero detections at those 12 starting poses.

For the recognition task, 12 sign approaches and 12 signal approaches were each rendered at 12, 20 and 30 m. The evaluator checked for a visible change at the target between sign-present/absent or red/amber/green exposures. Projection metadata stays in the source archive. All variants of one site share a split. The held-out 30 exposures come from four physical approaches, so they measure sensitivity to distance and phase on a small set of junctions.

The bundle contains a private `halo/` DatasetDict for training and validation, a local `sealed/test.parquet`, per-row provenance, checksums and stop-tracking results. The official Halo processor and completion-only collator accepted both tasks on CPU. Each image produced 308 patches. Only the answer and its message delimiters received loss.

## Rebuild and run locally

Start the Vite development server with `npm run dev`. The collector uses a separate headless Chrome instance. Supply the original Nike JSONL and its sibling `.inputs.zip`. New output paths must be empty.

```sh
uv run training/inkling/collect_stops.py http://127.0.0.1:5173 stops-0.13.142.zip
uv run training/inkling/collect_stops.py http://127.0.0.1:5173 controls-0.13.142.zip --control-pairs
uv run training/inkling/build_navigation.py /path/to/d1-nike-complete-0.13.139.jsonl \
  stops-0.13.142.zip controls-0.13.142.zip ~/.cache/self-drive/datasets/inkling-driving-v2
```

Start a [simulator worker](../README.md#run-one-worker). The commands below use an Inkling IQ4_NL GGUF and its matching vision projector in one revision subdirectory of `models`, alongside `llama-b12973/llama-server`. One local server is owned by the command and released on exit. On macOS it stops under host memory pressure or when the measured model process tree exceeds 23.5 GiB. Add `--adapter /path/to/adapter.gguf` for a trained checkpoint.

```sh
models="$HOME/.cache/self-drive/inkling-2-mini"
data="$HOME/.cache/self-drive/datasets/inkling-driving-v2"
uv run drivers/local_vision/inkling_worker.py /tmp/westward-workers.json --local-dir "$models" --ticks 120
uv run training/inkling/score_controls.py "$data" --local-dir "$models"
uv run --with mlx-vlm==0.8.1 training/inkling/score_controls.py "$data" --model d1
```

Use `--camera-archive /path/to/controls-0.13.142.zip` on either scorer to include the same pixel-derived stop and signal estimates that the driver sees. The scorer matches the scaled image by content hash. Each independent exposure starts without a prior stop track. D1 uses its native choice API and Mini uses constrained decoding. The D1 checkpoint must already be cached locally.

To compare driving decisions before a route run, score the same maneuver-balanced validation rows on each local model. The sample has up to eight rows per observed maneuver. The output records the row IDs, maneuver agreement, exact maneuver/rack agreement and mean absolute normalized rack error.

```sh
uv run training/inkling/score_driving.py "$data" --local-dir "$models" --adapter /path/to/adapter.gguf
uv run --with mlx-vlm==0.8.1 training/inkling/score_driving.py "$data" --model d1
```

For a first-contact route comparison, give each driver the same seed and pass `--stop-on-contact --stall-seconds 120` to `inkling_worker.py`. Its per-decision evaluator output includes cumulative route progress, time, speed, contact counts and model inference latency. The stall deadline resets on each additional 2 m of forward route progress. These measurements are recorded after choosing and applying the action.

Save the worker's JSONL output to replay a run with all eight camera feeds, the model's decision, the applied pedals and the terminal outcome. The replay advances the same simulator with the recorded commands and checks frame, time, speed, route progress and contacts at every decision before publishing the MP4. New worker traces retain the structured observation supplied to the model after checkpoint-specific camera processing. The renderer verifies each mounted camera JPEG against the inference capture before drawing the fitted lane, road users and traffic controls. Older traces without these observations retain the camera-only layout. Playback defaults to simulation speed; pass `--playback-rate 4` for a fourfold replay.

```sh
uv run training/inkling/replay_drive.py /tmp/westward-workers.json drive.jsonl drive.mp4 \
  --seed 21497 --label "Inkling 2 Mini / local adapter"
```

### First local training results

The first Halo run trained a rank-16 attention adapter for 1,000 optimizer steps on 7,995 training examples. One H200 completed the epoch and validation in 2 hours 17 minutes. Training loss was 0.544 and validation loss was 0.447 over 1,919 examples. The local runtime loaded the exported adapter at scale 1 on the IQ4_NL base. On five validation images, one per control class, its top choice matched the original BF16 GPU checkpoint on all five.

| Local measurement | Base Mini | Tuned Mini | D1-2B |
| --- | ---: | ---: | ---: |
| Maneuver agreement, 56 validation scenes | 10/56 | 18/56 | 11/56 |
| Exact maneuver and steering agreement, same scenes | 1/56 | 14/56 | 5/56 |
| Mean absolute normalized steering error | 0.360 | 0.043 | 0.045 |
| Traffic control recognition, 30 held-out camera images | 22/30 | 29/30 | 25/30 |
| Recognition with onboard visual estimates, same images | 28/30 | 28/30 | 29/30 |

On the fixed maneuver-balanced validation sample, step 100 scored 12 correct maneuvers and 7 exact joint choices. Step 1,000 scored 18 and 14 and qualified for the route run. Each control class had six test exposures from geographically withheld approaches. From the images alone, the tuned model recognized all six facing STOP signs and called one amber light red. With camera-derived estimates appended, it missed one facing STOP and one amber light.

**The tuned Mini failed to depart.** All three local drivers started on Burnside Bridge with traffic seed 21497, moderate density, route index 2 and ordinary navigation. Each received the same sensor contract and used the same actuator code. The test ended at the first contact or after 120 simulated seconds without gaining 2 m.

| Mac driver | Route progress | End of run | Median inference per decision |
| --- | ---: | --- | ---: |
| Base Mini | 6.0 m | First contact at 2.4 s | 4.47 s |
| Tuned Mini | 0.0 m | No progress at 120.2 s | 3.00 s |
| D1-2B | 415.8 m | First contact at 79.4 s | 0.12 s |

The tuned model selected hold with centered steering on all 601 decisions. The controller applied its requested brake each time and logged zero safety interventions. All three runs recorded zero people hit. This is one traffic seed on a known route. Retain D1 for driving while the Mini policy learns when to release the brake and correct steering drift. [Experiment metrics and artifact hashes](../../docs/results/inkling-v2-run-01/metrics.json)

Two development examples were saved for the next dataset review. Under seed 12331, holding from rest yielded zero progress over four seconds. A straight departure with the shared visual safety controller covered 18.05 m with zero contacts. In a second scene, the early checkpoint held a small right steering target for 2.4 seconds and made contact. Centering the steering over the same interval advanced 12.94 m with zero contacts. The records retain the pre-action camera input and each branch outcome. Their evidence covers these short intervals.

## Run Halo on a credited GPU

Halo is the post-training framework used by the competition. Modal and Hugging Face Jobs both supply the NVIDIA GPU. Both launchers use the same private fit data, pinned Mini checkpoint, rank-16 attention adapter and Halo 1.3.0 Hopper container. The full network stays intact. The official Halo example expands the base weights to about 52.8 GB before training. The available RTX 4090 has 24 GB. [Competition rules](https://whitecircle.com/halo/competition) · [Official Mini configuration](https://github.com/whitecircle/halo/blob/85b2d5569cf63d621ebe72243f0675e353854675/examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml)

| Provider | One H200 | How this repo uses it |
| --- | --- | --- |
| Modal | About $4.99 GPU/hour plus CPU and RAM | Private named volume. Existing launcher, maximum one container. [Pricing](https://modal.com/pricing) |
| Hugging Face Jobs | $5.00/hour | Private bucket, explicit billing namespace and persistent checkpoint directory. [Pricing](https://huggingface.co/docs/hub/jobs-pricing) · [Docker jobs and volumes](https://huggingface.co/docs/huggingface_hub/guides/jobs) |

The HF command below verifies the fit checksums and prepares a job locally. `--launch` starts a billable one-step run. The Modal command immediately starts its one-step run. Confirm the credit balance in the selected workspace first. Both support `--full` for up to four hours. Use measured optimizer-step time to decide the step budget. A four-hour limit may end the job before an epoch finishes.

```sh
uv run training/inkling/hf_train.py "$data" --namespace YOUR_CREDITED_NAMESPACE
uv run training/inkling/hf_train.py "$data" --namespace YOUR_CREDITED_NAMESPACE --launch
uvx modal run training/inkling/modal_train.py --bundle "$data"
```

## Evaluate improvement over D1

First score raw control recognition and recognition with reconstructed evidence on the same exposures. Then run the local tuned adapter, base Mini and D1 on identical traffic seeds with the navigation-only contract, shared controller and control cadence. Record route completion, red crossings, rolling stops, vehicle contacts, pedestrian and cyclist impacts, time stopped on clear road, travel time and intervention rate. A controller rescue and an unaided model decision should count separately. The published D1 Nike film used its historical input contract and is a separate reference.

Use training seeds for a round of learner-error collection, prioritizing late red or STOP braking, blocked-path recovery, unsafe release into cross traffic and excessive waiting. Independently label alternatives on simulator branches. Reserve fresh seeds for accepting the final checkpoint. A proposed promotion target is completion on all comparison seeds with zero contacts and control violations, plus at least 15% less clear-road waiting than D1 when D1 has measurable waiting. Also report trip time and Mac inference latency. [Dataset aggregation in imitation learning](https://proceedings.mlr.press/v15/ross11a.html)

Run `python training/inkling/export_adapter.py CHECKPOINT BASE_CONFIG LLAMA_CPP OUTPUT.gguf` in the converter environment. Supply the pinned Mini configuration directory and a checkout of llama.cpp at the linked revision. The script verifies finite weights, checks for learned output weights and exports from a temporary copy of the trained LoRA. The pinned llama.cpp converter needs the alias `self_attn.r_proj.linear` for `self_attn.relative_position_bias.linear`. Compare output rankings against the GPU checkpoint before scoring the GGUF adapter on the Mac. [Inkling converter](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/conversion/inkling2.py)

## Historical D1 distillation bundle

### Historical dataset

The 18,496-decision recording yielded 1,130 training examples, 263 validation examples and 256 sealed test examples. Of 31 paired interventions, five met the physics margin. Seventeen other examples met the independent clear-road check. All 22 agreed with D1. This version teaches D1 behavior. It contains one training example of a right lane change and zero labeled reverse maneuvers. A stronger recovery policy needs additional drives. The actual training input passed the official Halo row processor and Inkling collator on CPU, with 198 image patches and only the answer letter and message delimiters supervised.

### Rebuild v1

Install the simulator's Node dependencies with `npm ci`. Supply the original JSONL, its matching `.inputs.zip` and `.result.json` from the unbranched simulator 0.13.139 Burnside Bridge to Nike recording (moderate traffic, seed 8421, route 2).

```sh
uv run training/inkling/build.py /path/to/d1-nike-complete-0.13.139.jsonl \
  ~/.cache/self-drive/datasets/inkling-driving-v1
```

Each example has the eight-camera contact sheet and camera-based road reconstruction, the current vehicle instruments, onboard turn guidance, and the offered maneuvers with target speeds and predicted endpoints. The assistant labels one maneuver with a single letter. The shared prompt assigns letters by a hash of the pre-action pixels and maneuver name, so a fixed letter does not identify a maneuver. Both the original JPEG and the decoded RGB composite must match the recording's SHA-256 hashes.

The builder keeps multi-choice decisions where the D1 answer matches the executed maneuver. Within each 100 m block, it caps common maneuvers and spaces observations of the same action and label source at least two simulation seconds apart. Exact duplicate images are removed globally. Two contiguous stretches each are reserved for validation and for test, with a 65 m exclusion on both sides of each boundary. These splits measure transfer to other sections of the same recorded drive. Other traffic seeds and recovery from the learner's own errors require closed-loop evaluation.

Two offline checks supplement the demonstrations.

- For clear, straight road, the recorder's two independent scene snapshots establish whether the offered forward path fits the pavement and clears recorded road users and nearby stop lines. This check can abstain.
- For selected two-choice decisions in the first six simulated minutes, the headless traffic simulation replays the original prefix, changes one 200 ms control, then runs the same remaining controls to the three-second mark. The original branch must reproduce endpoint speed and odometer within 0.002 m/s and 0.002 m. The label requires road motion, zero observed contacts and red crossings, a minimum 1.5 m of actor clearance, and at least 0.55 m of additional route progress over each safe alternative. A faster departure does not replace a safe demonstration near a mapped control. This evaluates a short intervention, with road and traffic physics; tree rendering and the graphics city's tree collider are omitted from the headless replay.

The `halo/` directory contains embedded image bytes and only the train and validation splits. `sealed/test.parquet` stays local for final scoring. `manifest.json` records counts, action frequencies, filters, revisions and file hashes. Frame identifiers, simulator measurements, D1 answers, and comparison outcomes are in separate audit files. Both launchers upload only the fit splits under `halo/`.
