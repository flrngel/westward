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
