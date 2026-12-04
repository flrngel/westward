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
