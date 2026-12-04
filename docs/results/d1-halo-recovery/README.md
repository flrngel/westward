# D1 recovery training on Portland streets

Two rounds of full-weight post-training improved held-out decisions and reduced contact on the opening section of the Nike route. The latest checkpoint recorded zero contacts in five local drives, stalled in four, and ended the fifth off-road at the time limit. Its median progress on the three fixed traffic seeds was 300.8 m versus 415.9 m for the original. The original checkpoint remains the default. [Five-drive comparison](#five-local-drives-with-the-bridge-checkpoint) · [Machine-readable measurements](metrics.json)

## What changed in the data

The first D1 training corpus contained 1,032 training scenes, all with centred steering history and no upcoming navigation turn. It topped out at 7.84 m/s. In two local driving failures the model kept accelerating and steering left. A deterministic control replay measured peak deviation from the original planned lane of 19.3 and 20.1 m. The third run struck traffic on the bridge after braking.

The new collector captures an observation every 0.2 simulated seconds at 27 independent Portland sites. A driving teacher, the previous D1 and short steering disturbances influence the vehicle's actual motion. The teacher labels every present observation before the next motion step. The driver sees eight mounted cameras, front-camera history at 0.4 and 0.8 seconds, reconstructions from the pixels, vehicle instruments and ordinary turn-by-turn navigation. Precise geometry, fixture IDs, simulated actors, outcomes and teacher labels stay outside the model's input.

| Acquisition | Result |
|---|---:|
| Eligible observations before training-only sampling | 5,869 |
| New continuous episodes, including marked-crossing pairs | 87 |
| Fit / validation / held-out test observations | 2,551 / 984 / 965 |
| New recovery training observations with a turned steering wheel | 1,127 |
| Above the first corpus's maximum speed | 401 |
| Immediately following an action by the previous D1 | 160 |
| Turn exits / steering unwind examples in the selected training set | 123 / 97 |

The first three rows describe the full corpus. The last four describe the 2,103 selected main recovery observations in the training split. The other 448 training observations are 360 retained STOP/signal examples and 88 matched-crossing observations. The train, validation and test groups use different locations, seeds and episodes. Both models have the same action choices and the same vehicle actuator. All through-route driving comparisons use the unchanged simulator.

![Paired mounted-camera inputs from the training split](crossing-example.jpg)

The two views show the same vehicle history, instruments and navigation. In the left image the native pedestrian enters the marked crossing. In the right the pedestrian remains outside the vehicle's path. All three splits contain a pair with different front-camera pixels and different teacher decisions before the vehicle controls diverge. All six teacher drives cleared the crossing without contact. These are acquisition checks. The model's decisions are measured separately.

The fit uses the same original LiquidAI/d1-2B weights and the same full-weight Halo training recipe as the previous round. Spatial isolation, held-out archives, deterministic replay and the new traffic seed are described in the [experiment protocol](https://github.com/flrngel/halo-private/blob/work/competition/westward/RECOVERY.md).

## Two-epoch recovery result

One H100 updated all 1,918,181,888 trainable parameters in 1,276 optimizer updates over 34.6 minutes. The smoke checkpoint matched both native choices on reload with zero score difference. Validation selected step 1,276. Mean joint accuracy over three paired resamples of held-out episodes on CUDA rose from 27.83% for the original model to 59.58% for v2.

| Traffic seed | Original D1 | First post-training | Continuous recovery |
|---|---:|---:|---:|
| 59173 | 415.9 m | 295.9 m | 243.9 m |
| 64091 | 415.4 m | 288.0 m | 287.8 m |
| 71633 | 415.9 m | 28.1 m | 289.0 m |
| 884239 | 347.1 m | 291.2 m | 299.6 m |

These are metres of route progress before the drive ended. On 59173 the recovery model broke the bridge railing and became airborne, then wrecked on landing with zero registered object contacts. The other three v2 drives ended at contact. All four finished short of the original D1. The simulator’s default policy remains the original checkpoint.

## Learning to recover before crossing a lane boundary

In the last 20 decisions of each of these four v2 drives, the model requested the same left steering target every time. Replaying 59173 showed that the car was already pointing 8.3° away from its intended lane while its centre was only 0.24 m from the planned path. This motivated a second dataset focused on recognizing and correcting a heading error at speed.

We drove 32 episodes on four other Portland bridges and four divided arterials. The fit used Fremont Bridge, Marquam Bridge and two arterials. Broadway Bridge and a third arterial supplied validation. Ross Island Bridge and the fourth arterial supplied the held-out test. All eight sites are outside the evaluation route. We retained the road geometry and tracking errors in a separate audit record. Only the mounted camera images, pixel estimates, vehicle instruments and ordinary navigation were exposed to D1.

One training episode on Fremont Bridge illustrates why the recorded sequence matters. A short left steering disturbance started at 0.8 s. At 1.4 s the expert took over, applied right steering and slowed. The car continued to drift left for another second before its lateral motion reversed.

| Time | Heading error | Lateral displacement | Applied action |
|---|---:|---:|---|
| 1.2 s | −7.1° | −0.25 m | Last left steering disturbance |
| 1.4 s | −14.3° | −0.69 m | Steer right and slow |
| 1.8 s | −22.2° | −2.15 m | Maintain right steering and brake |
| 2.4 s | −1.3° | −3.21 m | Reduce right steering as heading recovers |

Across 16 induced disturbances, the teacher finished 15 within 0.5 m and 3° of the intended lane. A Naito Parkway recovery ended in a collision. The raw record preserves it, and the five decisions leading to the collision were excluded from training. The fit contains 647 new bridge and arterial observations, 205 previous STOP/signal observations, 69 matched pedestrian-crossing observations and 206 previous recovery observations. Validation and test each contain 336 decisions. The maximum training speed was 39.8 mph. Of the new training observations, 47 already had at least 4° of heading error while still within 0.9 m of the lane centre.

## Five local drives with the bridge checkpoint

The v3 fit continued from the exact native v2 weights. A fresh smoke checkpoint reproduced its decisions after reload with zero score difference. Full-weight training took 282 updates in 7 min 27 s on one H100. On the new bridge and arterial test set, mean joint accuracy on CUDA was 45.93% for the original D1 and 61.31% for v3 across three paired episode resamples. V2 and v3 have different test sets. Their CUDA percentages describe different tasks.

The local 4-bit comparison used moderate traffic, the same initial position, route variant, vehicle and actuator, with a 120 s limit per drive. A physical contact, disabled vehicle or 45 s without 2 m of route progress ended a trial early. Replaying the recorded commands reproduced speed, route progress and termination for all 15 original/v2/v3 drives. The table reports credited progress along the route.

| Traffic seed | Original D1 | First post-training | Continuous recovery (v2) | Bridge recovery (v3) |
|---|---:|---:|---:|---|
| 59173 | 415.9 m | 295.9 m | 243.9 m | 300.7 m, stalled |
| 64091 | 415.4 m | 288.0 m | 287.8 m | 300.8 m, stalled |
| 71633 | 415.9 m | 28.1 m | 289.0 m | 342.5 m, stalled |
| **Median on the three fixed seeds** | **415.9 m** | **288.0 m** | **287.8 m** | **300.8 m** |
| 884239, reserved for v2 | 347.1 m | 291.2 m | 299.6 m | 266.7 m, stalled |
| 971731, reserved for v3 | 415.9 m | — | 266.5 m | 415.9 m, reached time limit off-road |

V3 had zero recorded collisions, pedestrian or cyclist hits, or railing breaks on five drives. Four ended stationary. On the fifth it crossed an amber light, left the road at 118.8 s and was moving at 11.9 mph when the 120 s window ended. In the same traffic the original D1 hit a building after 79.2 s. None of the five v3 trials reached Nike. The median on the fixed seeds was 13.0 m higher than v2 and 115.1 m lower than the original.

### What made the car stop

For the final 225 decisions on each of the four stalled runs, D1 chose to hold the brake with centred steering. The actuator recorded zero overrides in those windows. The scene replay places the first two stops roughly 44 m before the governing signal. They included 4.8 s and 6.6 s of sampled green time with no actor centre in a corridor extending 25 m ahead and 2.3 m to either side. On seed 884239 the replay found no governing control within 75 m and no actor in that forward corridor at any stationary sample. These measurements describe the world around the car. They do not establish which light or object the model recognized.

An audit of the new bridge training data found only 17 observations at a wheel speed below 0.15 m/s. All came from one episode and all were labeled hold. The retained v2 examples included some starts. The new bridge episodes supplied no examples that taught the car when to restart from rest. A next dataset should pair a justified stop with the first safe restart at the same approach, and score both decisions in sequence on unseen approaches.

## What the local model learned

On the 965 v2 test observations, joint maneuver and steering accuracy was 30.78% for the original, 20.62% for the first tuned model and 59.17% for v2. On the separate 336-observation bridge test, v3 improved over its parent in exact steering and stopping. Its accuracy at choosing the direction of a required correction decreased slightly.

| Mac measurement on the same 336 bridge and arterial observations | V2 | V3 |
|---|---:|---:|
| Correct maneuver and exact steering target together | 59.23% | 70.83% |
| Exact steering target | 64.29% | 74.11% |
| Correct direction when a steering correction was needed | 69.60% | 68.00% |
| Stop recall | 1.64% | 67.21% |
| Go recall | 99.27% | 98.18% |

One held-out pedestrian pair kept the instruments, navigation and prior controls identical. Exactly 235 front-camera pixels differed at the audited decision. The teacher called for slowing with a pedestrian on the crosswalk and proceeding with the path clear. All four checkpoints chose to proceed in both scenes. On the later release frame the teacher proceeded. V2 and v3 both chose to hold. This test identifies a missed hazard and a missed restart at one crossing. The zero person-contact count on the five short v3 drives cannot establish pedestrian recognition.

The next collection should include matched pedestrian arrival, occupancy and clearance sequences at many independent crossings, with visible and partly occluded approaches. It should also capture genuine green-light and queue releases after sustained stops. Evaluate the first justified brake, premature release into an occupied crossing, delay after clearance, and continued route progress on fresh traffic. The earlier training format counted many frames from the same approach as separate decisions.

## Compute and artifacts

Modal reported $4.11 of usage across seven apps for the two follow-ups, including the native evaluations and CPU checks. All seven stopped with zero running containers. In the Halo CPU convention run, 723 checks passed, four skipped, 24 failed and 19 errored. All 43 failing or erroring test IDs also failed or errored on the unchanged competition base in the same image. The training, reload, MLX export and local driving comparisons completed.

The fitted weights and raw sequences are under `~/.cache/self-drive/{training,datasets}/d1-recovery-v2` and `~/.cache/self-drive/{training,datasets}/d1-bridge-v3`. Each training directory contains a native checkpoint, an opt-in `mlx4` export, the independent fit and evaluation archives, and control logs. The private protocol describes how to reproduce collection and scoring. [Protocol and commands](https://github.com/flrngel/halo-private/blob/work/competition/westward/RECOVERY.md) · [Per-seed incidents, safety counts, dataset hashes and training receipts](metrics.json)
