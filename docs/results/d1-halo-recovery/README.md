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
