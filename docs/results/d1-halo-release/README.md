# When does D1 stop and start again?

The previous local checkpoint stayed on the brake for 45 seconds in four of five Burnside–Nike drives. On a separate crossing it requested forward motion as a person entered the road and kept the brake applied after the person left. This experiment measures both mistakes.

![Matched training examples at a crossing, a traffic light and a traffic queue](matched-camera.jpg)

Each row shows the same crop of two mounted front-camera images with identical vehicle instruments, navigation and applied-control history. The text shows the intended teacher decision. The blocked and clear views are separate physical simulator runs. [Frame IDs, crop bounds and action labels](matched-camera-source.json)

## Driving data

The recorder ran 60 episodes at 15 Portland locations. It approached and started from rest at seven pedestrian crossings, four governing signals and four stopped-traffic sites. The 30 occupied runs had to drive at least four metres after clearance. All 60 teacher drives arrived. The new sites exclude the evaluation route and the roads used in the previous corpora.

| | Training | Validation | Independent test |
|---|---:|---:|---:|
| Fresh physical sites | 8 | 3 | 4 |
| Fresh episodes | 32 | 12 | 16 |
| Fresh decision observations | 1,184 | 466 | 562 |
| Earlier training observations retained | 420 | 0 | 0 |
| Pairs with matching instruments and opposing actions | 126 | 45 | 60 |

The onboard policy receives eight current cameras, two earlier front images, vehicle instruments and coarse turn-by-turn directions. It makes a decision every 0.2 seconds. V4 estimates lateral motion from front-camera pixels, supplies the estimates to D1 and magnifies one forward crop in the camera mosaic. A feature can represent a pole, a shadow or a person. The driving input contains no simulator actor list, true poses, painted-line distances or signal-controller state. [Camera transform](../../../drivers/local_vision/forward_motion.py) · [Vehicle and navigation input contract](../../../drivers/local_vision/navigation_policy.py)

The training split includes 409 held-brake observations and 16 first-release observations. A clear-from-rest twin supplies additional examples where the vehicle has the same recent brake history and the way ahead is open. Each observation trains the maneuver and steering outputs. A second loss rewards the model when it is more willing to yield on the blocked member of a verified pair. Matching the teacher on both observations is scored jointly. [Frozen training and evaluation protocol](https://github.com/flrngel/halo-private/blob/work/competition/westward/RELEASE.md)

## Physical scoring

For a signal or a crosswalk the judge checks where the vehicle body first overlaps the paint at 60 physics ticks per second. It interpolates the time of entry within a tick and checks the control at that instant. The trial also measures contact, brake decisions while occupied, time to move after clearance and actual progress. The model's next images come from the vehicle motion produced by its own pedals and steering. All physical scoring takes place outside the model input.

In a validation run the v3 driver requested braking on all 22 approach decisions. The front of the car still crossed red at 2.37 m/s (5.3 mph). Classifying the light correctly or logging zero contacts would miss this failure.

## What changed after driving validation

The first V4 epoch learned to restart when a pedestrian cleared. With calibrated service braking it physically completed all 12 validation runs. It still requested forward motion twice on the occupied moving-pedestrian approach and once on red. The final V4 epoch scored higher on prerecorded validation pairs. On the same moving red approach its calibrated car entered the stop line at 4.00 m/s. Saving an intermediate checkpoint made this difference visible.

For the V5 repair, the interim D1 drove short sections on four training streets. The collector varied approach speed from 4.5 to 8.5 m/s and initial distance from 15 to 27 m. The driving teacher took over when the model requested unsafe acceleration or insufficient braking. It recorded eight premature forward choices and seven cases where the model chose mild braking and the available distance required a full stop. All 24 collection drives physically cleared their conflict. The 132 new observations and 640 retained observations contain 138 paired blocked/clear examples. Validation uses the original 466 observations on different streets. [Commands and acquisition receipts](https://github.com/flrngel/halo-private/blob/work/competition/westward/moving_repair.md)

V5 gives D1 two additional camera estimates. A 4.5 KiB appearance classifier searches the forward image for upright shapes. It reports a bearing, pixel height and match score. A second feature reports up to two near-axis signal aspects and how many cameras see each head. Either estimate can be wrong. The appearance model was fit on paired training renders and hard background negatives. Its installed parameters reproduced byte for byte from training data. On eight sampled training and validation observations, the training exporter and the local driver generated identical camera JPEGs and prompts. [Camera context implementation](../../../drivers/local_vision/camera_context.py)

| Halo full-weight fit | V4 | V5 repair |
|---|---:|---:|
| Initial checkpoint | V3 | Final V4 |
| Training observations | 1,604 | 772 |
| Trainable parameters | 1,918,181,888 | 1,918,181,888 |
| H100 optimizer updates | 802 | 193 |
| GPU trainer time for completed attempt | 25.7 min | 6.9 min |
| Save/reload probe score difference | 0 | 0 |
| Correct action on both sides of 45 validation pairs | 41 | 44 |
| Exact maneuver and rack on all 466 validation observations | 86.1% | 79.6% |

The first V4 fit attempt was preempted. The table uses the completed attempt's training clock. Matched camera pairs reuse nearby frames in each trajectory, so the number of independent locations is smaller than the number of observations. Candidate selection uses the car's physical trajectory on the validation streets.

Closed-loop imitation-learning studies have measured drivers that associate low speed with continued braking. This motivates matching vehicle history while changing the visible reason to stop. Our experiments measure the behavior directly. A physical stop can also come from a real obstruction, an optical false positive or the brake controller. TransFuser's public evaluation discussion records an example of surrounding simulator traffic failing to move. Bench2Drive measures specific abilities on distinct closed-loop scenarios, which informed the use of independent crossing, signal and queue sites here. [Cultrera et al.](https://fedebecat.github.io/assets/papers/cultrera2023addressing.pdf) · [TransFuser evaluation discussion](https://github.com/autonomousvision/transfuser/issues/16) · [Bench2Drive](https://papers.nips.cc/paper_files/paper/2024/hash/017761f94a1cd66d01c041aff85492c4-Abstract-Datasets_and_Benchmarks_Track.html)

### What reaches the model

```mermaid
flowchart LR
    Sim[Simulator physics and rendering] --> Cam[Eight mounted camera views]
    Sim --> Bus[Wheel speed, steering, pedals and IMU]
    Nav[Coarse turn and speed limit] --> D1[Local 4-bit D1]
    Cam --> Vision[Road users, lane paint, signs and lights]
    Cam --> Motion[Front-camera history and upright appearances]
    Cam --> D1
    Vision --> D1
    Motion --> D1
    Bus --> D1
    D1 --> Action[Maneuver and steering target]
    Action --> Servo[Steering, throttle and brake controller]
    Vision -->|Visual stopping distance| Servo
    Servo --> Sim
    Sim -.->|Exact geometry and actor state| Judge[Offline teacher and physical judge]
    Judge -.->|Expert labels on training sites| Fit[Full-weight Halo post-training]
    Fit -.->|Frozen weights| D1
```

The driver's turn instruction and speed limit come from ordinary navigation. The exact conflict position and signal phase enter the teacher for supervision and the judge for scoring. During a scored drive the selected weights are frozen.

## Frozen model and independent native scores

V5 with the service-brake actuator passed all 12 local validation drives. V4 with the same actuator passed ten and crossed an occupied stop line once. V5 still requested forward motion once on red. The selection record fixes the weights, camera contract and actuator before opening the independent street and traffic cases.

The independent archive contains 562 observations from 16 drives at four new locations, including 60 paired decisions. Each comparison below uses identical camera images and text for all three weight sets in that row. Local production drivers keep the input contract associated with their checkpoint.

| Camera inputs | Native weights | Both arms correct | Exact maneuver and steering |
|---|---|---:|---:|
| V4 motion features | Original D1 | 1/60 | 41.8% |
| V4 motion features | V3 | 25/60 | 67.1% |
| V4 motion features | V4 | 50/60 | 85.9% |
| V5 visual context | Original D1 | 1/60 | 44.1% |
| V5 visual context | V4 | 49/60 | 86.8% |
| V5 visual context | V5 | 50/60 | 84.2% |

On this Mac the quantized V5 export agreed with its native checkpoint on both outputs for 560 of 562 independent observations. The maneuver alone agreed on 561. The V4 export agreed on both outputs for 557 and on the maneuver for all 562.

The V5 increase from 41 to 44 correct validation pairs did not carry over to additional correct pairs on the independent archive. The native evaluator records one model prediction per observation and resamples whole episodes from those predictions.

## Independent local stop-and-restart drives

The frozen four-bit V5 drove all 16 independent scenarios to their exits with zero contacts and zero occupied-paint entries. It passed 15 of 16 under the stricter decision criterion. At one moving pedestrian approach it requested forward motion once while the crossing was occupied. In the stopped-lead trials it also requested creep or proceed nine times while the lead was still blocking the way. The vehicle made no contact. The strict grade rejects a forward request at an occupied pedestrian crossing and checks actual entry at a red stop line. At the eight previously blocked starts, physical restart took 0.4 to 2.2 seconds after clearance. [Watch the moving pedestrian and traffic signal with real model inputs and decisions](crossing-and-signal-reconstruction.mp4)

### What the signs and steering scores cover

V5 applied a stopping maneuver on all 16 labeled STOP approaches in the earlier driving probe. When separately asked to identify the visible control from raw camera images, it named 16 of 18 facing STOP signs correctly. In 18 matched views with no facing control it called 16 green and only two empty. On these same 36 photographs the original D1 classified 36 correctly, V3 scored 27, V4 scored 18 and V5 scored 18. The action-only fits regressed on explicit control identification even as braking decisions improved.

Of 772 V5 training targets, 551 request centered steering, 11 ask for a left maneuver, 11 ask for a right maneuver and none ask for reverse. On the independent archive, 516 of 562 target steering commands are centered. All 562 maneuver targets are hold, approach-stop or proceed. This archive measures decisions at the sampled conflicts. It cannot measure steering recovery on an unfamiliar urban trajectory. The Nike drives below test what happens when those errors accumulate.

## Four local policies on matched streets and traffic

The original D1 and V3 use their historical onboard input and braking calibration. V4 and V5 use their checkpoint-specific camera transform and the calibrated service brake. On five seeds the original never requested the action affected by that calibration. An independent run of the sixth with the service brake changed distance by less than 0.01 m and ended in the same contact. Each pair requires the correct action on both the occupied and clear images. A physical exit means the car reached the end of the scenario. The strict grade additionally scores its stopping and restarting behavior.

| Local policy | Correct paired choices | Physical exits | Strict passes | Occupied-paint entries | Fixed three-seed median | Contacts on six road trials |
|---|---:|---:|---:|---:|---:|---:|
| Original D1 | 0/60 | 10/16 | 9/16 | 6 | 415.9 m | 6 |
| V3 | 25/60 | 12/16 | 12/16 | 1 | 300.8 m | 0 |
| V4, service brake | 50/60 | 15/16 | 15/16 | 1 | 280.7 m | 0 |
| V5, service brake | 50/60 | 16/16 | 15/16 | 0 | 451.2 m | 4 |

| Local driver | Correct maneuver / 562 | Correct maneuver and steering / 562 | Correct STOP or empty identification / 36 |
|---|---:|---:|---:|
| Original D1 | 292 | 247 | 36 |
| V3 | 475 | 398 | 27 |
| V4, service brake | 533 | 484 | 18 |
| V5, service brake | 516 | 472 | 18 |

Each traffic trial ends at first contact, disablement, 45 seconds without 2 m of additional progress, arrival, or 120 simulated seconds. The fixed-three median uses the first three historical seeds. The sixth seed was sealed until selection. All 24 traces passed independent physics replay. The human operator and scorer have access to exact route progress and contact types.

| Traffic seed | Original D1 | V3 | V4 | V5 |
|---|---|---|---|---|
| 59173 | 415.9 m, building contact | 300.7 m, stall | 410.3 m, time limit | 419.2 m, traffic vehicle contact |
| 64091 | 415.4 m, pedestrian contact | 300.8 m, stall | 265.8 m, stall | 474.8 m, time limit |
| 71633 | 415.9 m, building contact | 342.5 m, stall | 280.7 m, stall | 451.2 m, traffic vehicle contact |
| 884239 | 347.1 m, traffic vehicle contact | 266.7 m, stall | 266.7 m, stall | 359.8 m, traffic vehicle contact |
| 971731 | 415.9 m, building contact | 415.9 m, time limit | 279.8 m, stall | 415.9 m, time limit |
| 2089127 | 350.1 m, cyclist contact | 421.3 m, stall | 504.0 m, time limit | 359.3 m, building contact |

Across six runs the median distance was 415.7 m for the original D1 and 417.5 m for V5. The original made six contacts, including one pedestrian and one cyclist. V5 made four contacts, three with traffic vehicles and one with a building. Its bumper crossed five green and three amber signals. These six trajectories offered no red or STOP crossing for road-level compliance scoring. V3 and V4 recorded zero contacts within the horizon, alongside five and four stalls respectively. Every trip fell short of Nike. V5 is available as an explicit local checkpoint. The original remains the default for comparisons.

## Fresh Nike trip

V5 drove 79.4 simulated seconds on the sealed traffic seed 2089127. At 66.52 seconds it first left West Burnside Street's drivable surface. It briefly regained the roadway. At 79.32 seconds it struck a building at 9.0 mph. Route progress at termination was 359.3 m. Peak speed was 29.9 mph. No pedestrians or cyclists were struck.

There were 397 D1 decisions and 98 camera-based road-user speed interventions. The wheel target stayed left for several seconds approaching the first road departure. During the final 6.4 seconds all 32 commands requested the same right steering target (+0.06), including 20 decisions to ease right. The observed trajectory and commands establish the failure; they cannot isolate the camera estimate responsible. The car reached 15.23 m from the original route. Independent physics replay recovered the building impact at tick 4,759 and matched per-step progress to within 0.000001 m. The stop-and-release drills and the full-route attempt measure different driving skills.

[Watch the complete 4× Nike attempt](nike-camera-reconstruction-4x.mp4). The 19.85-second replay includes all 397 decisions through the first contact. Each decision is shown with the eight camera frames available when D1 made it. The contact counters describe the outcome after that command. The mint line is the lane center fitted from paint. Front-camera markers and the vehicle-relative plot project the road-user positions from the model input. A violet ring marks an upright shape candidate. The plot places observed lights by their estimated position, and the readout lists near-axis signal colors and the tracked STOP state. A blank area has no corresponding observation. V5 has no explicit reconstruction of walls, building footprints or a complete drivable-surface mesh.

The first movie omitted the model observations. A new local inference run reproduced all 397 original decisions, applied controls, interventions and physics outcomes. The recorder now saves the exact structured state from the inference prompt together with hashes of the model image, prompt and eight source camera JPEGs. All 3,176 source JPEGs matched during rendering. The frozen training metrics retain the original movie digest. [Current movie digests and verification](reconstruction.json) · [Per-decision observations, compressed JSONL](v5-nike-observations.jsonl.gz)

The paint estimator returned a lane center on 141 of the 397 decisions. At 79.2 seconds the front camera faced a building. The estimator still fitted a line at −1.69 m and +8.8°, with 95% of its selected paint samples agreeing. D1 requested forward motion, 61% throttle and zero brake. The inlier fraction measures agreement among selected samples; it cannot establish that those pixels belong to a road.

### How the other checkpoints ended on the same fresh trip

| Frozen driver | Distance at the original endpoint | Terminal event |
|---|---:|---|
| Original D1 | 350.1 m | Hit a cyclist at 44.4 s |
| V3 | 421.3 m | Stopped making progress at 117.4 s |
| V4 with service braking | 504.0 m | Still on the road without contact at the 120 s time limit |
| V5 with service braking | 359.3 m | Hit a building at 79.4 s |

V4 was the only policy still driving at the imposed deadline. In a separately reported continuation, the simulator reproduced all 600 decisions and all 7,200 physics poses before extending the drive. V4 reached 538.2 m and stopped in a queue. The 45-second stall criterion ended the trip at 182.2 s with zero contacts. A vehicle occupied the forward 25 m corridor on 213 of 221 stationary decisions. Eight stationary decisions had both a green light and no nearby actor in that corridor. The observed queue limits how much of this delay can be attributed to the policy. This continuation leaves the original six-seed comparison at its fixed horizon.

## Reproduce the local drive

The selected policy is a 1.3 GiB four-bit MLX export on Apple Silicon. Its checkpoint marker verifies the installed camera transform. With [one worker running](../../../training/README.md#run-one-worker), these commands use the same eight-camera contract, actuator, seed and termination settings as the fresh trial. Use fresh output filenames.

```sh
checkpoint="$HOME/.cache/self-drive/training/d1-context-v5/mlx4"
uv run --with mlx-vlm==0.8.1 drivers/local_vision/inkling_worker.py /tmp/westward-workers.json \
  --model d1 --d1-dir "$checkpoint" --actuator service-1.6 --seed 2089127 \
  --ticks 7200 --stall-seconds 45 --stop-on-contact > /tmp/westward-v5-fresh.jsonl
uv run training/inkling/replay_drive.py /tmp/westward-workers.json \
  /tmp/westward-v5-fresh.jsonl /tmp/westward-v5-fresh.mp4 \
  --seed 2089127 --ticks 7200 --playback-rate 4 --label "Halo D1 V5 / 4x"
```

The evaluation advances one simulated decision after each inference. On the fresh run, median inference took 243 ms, the 95th percentile took 268 ms and 4 of 397 inferences finished within the simulated 200 ms decision interval. Video playback speed is independent of inference speed.


## Competition and compute

Both runs used Halo's Hugging Face fine-tuning track, the native D1 maneuver and steering choices, and full-weight training on a Modal H100. All 1,918,181,888 parameters were trainable. The paired-loss gradient tests passed and the modified files passed lint. The upstream competition conventions suite returned 723 passes, four skips, 24 failures and 19 errors. All 43 failing or erroring test IDs also failed or errored on the unmodified pinned upstream revision. [Competition rules](https://whitecircle.com/halo/competition) · [Halo source](https://github.com/whitecircle/halo)

Modal reported $3.79 of metered usage for the six applications in this experiment, including preflight, training and evaluation. All six stopped with zero running containers. This is the provider's usage measurement before any credit or payment reconciliation.

[Machine-readable results, data distributions, checkpoint hashes and per-seed physics audits](metrics.json)
