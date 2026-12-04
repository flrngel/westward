# D1 recovery training on Portland streets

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
