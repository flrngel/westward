# What D1 learned and where driving broke down

The practical target is a local D1 that travels farther and reaches Nike safely on unfamiliar traffic seeds under the same driving harness. Compare the original and candidate on uninterrupted departures. Count arrivals, route progress to the first incident or prolonged stall, contacts with people and vehicles, red crossings and road departures. Flag justified stops separately. Section starts supply training examples and cannot establish a continuous arrival.

## Earlier fits

| Fit | Observed failure | Lesson applied in the restored harness or dataset |
| --- | --- | --- |
| V1 | Joint maneuver and steering accuracy rose from 19.8% to 70.3%. All three drives hit something earlier. Median distance to first contact fell from 415.9 to 288.0 m. All 1,032 training scenes had centered steering history and no upcoming turn. | Collect actual driving histories at decision points and compare physical continuations. |
| V2 | In each of four failed trips the final 20 choices repeated the same left steering target. One car broke through the bridge railing and wrecked with zero registered object contacts. | D1 chooses among feasible trajectories in the restored harness. The controller executes steering. Route progress, road departure and disablement accompany contact counts. |
| V3 | Four of five trips stalled. The fifth ended off-road. The new bridge data had 17 near-rest observations, all from one episode and all labeled hold. | Distinguish a justified wait from a safe restart. Keep the camera, recent decisions, actual alternatives and the next three seconds of outcomes together. |
| V4 | The final epoch scored better on prerecorded pairs. On the moving red approach it entered the line at 4.00 m/s. | The Halo full-fit code now saves midpoint and final weights from the same run for physical comparison. The callback was exercised locally with a serialization fixture. A new Halo fit has yet to exercise this path. |
| V5 | It cleared 16/16 controlled scenarios and passed 15/16 strictly, but hit a building at 359.3 m on the sealed Nike seed. The last 32 commands held the same right steering target. Camera STOP/empty recognition fell from 36/36 for base D1 to 18/36. | This audit compares the onboard signal estimate with the governing physical signal. The present route data supplied no governing STOP approaches, so it cannot verify that STOP recognition has recovered. |
| Restored-harness local fit | All 1,148 maneuver training examples repeated D1's own choice. The 11 corrected training labels explained a hold. The original and new weights applied identical controls on all 300 steps of a 60-second drive and both traveled 344.36 m. | Supervise the maneuver itself when an alternative from the same state yields a better outcome. Distinguish examples which merely retain the base behavior. |

The past experiments used different controllers, training splits and drive horizons across generations. The comparisons above pair each checkpoint with its own evaluated baseline. The logs establish specific failure modes. They do not isolate a single causal training hyperparameter. Historical report sources are preserved at Git revision `cf97b57` under `docs/results/d1-halo-v1`, `d1-halo-recovery` and `d1-halo-release`. The [native local fit receipt](../../docs/results/d1-original-harness/local-post-training.json) includes the independent model and control checks.

## Which stalls can D1 influence?

The original D1 completed zero of three uninterrupted Nike drives in the restored temporal harness. We joined the final 450 camera/control exposures of each drive to the offline traffic reference at the exact frame. Each window spans 90 simulated seconds. These are exposures, including decisions held across frames.

| Traffic seed | What the policy could see and choose | Consequence for training |
| --- | --- | --- |
| 8421 | On 408/450 exposures the only choices were yield and approach the junction. Zero original training targets selected approach-junction. | This is an ordinary decision with missing supervision. The measurements alone do not establish that entering was safe. |
| 17389 | Yield was the sole choice on 435/450 exposures. A fallen rider remained in the near forward corridor on all 450. | Preserve a justified stop. Rewarding distance alone can teach the wrong behavior. |
| 29443 | Yield was the sole choice on 440/450 exposures. The onboard signal estimate was unknown on all 450, including 163 with the next governing signal green in the offline evaluator. | D1 cannot select a withheld maneuver. This mismatch needs work on signal association and feasible paths; a green reference alone cannot establish that the lane is clear. |

The source log and camera hashes and terminal reasons are in the [three-seed baseline](../../docs/results/d1-original-harness/multiseed-primary.json). The [correction ledger](../../docs/results/d1-original-harness/training-correction-review.json) records the terminal-window audit and individual training decisions. Simulator references and future outcomes stay on the evaluator side. These traffic seeds have been inspected and should be treated as development data for any future end-to-end performance claim.

## Which supervision survived review?

We reviewed every proposed change to the base choice against its camera sequence, reconstructed scene, available paths, measured baseline continuation and offline traffic. Two proposed forward labels associated an amber or red camera track at an intersection being cleared with green at a different stop line 43–44 m ahead. Several restarts were repeat views of one stalled approach. Some apparent corrections changed a maneuver name even though the base was already making progress or stopping safely.

Three of 44 proposed changes survived. At three restart decisions, yielding made zero progress in three seconds, while creeping gained 0.66 m, 3.47 m and 0.65 m, respectively. Both alternatives stayed on the road without a contact or red crossing. At a separate queue, substituting yield for approach-stop reduced the minimum lead clearance from 3.72 to 3.64 m and left the nearest rider or pedestrian clearance unchanged. That proposed preference was excluded. A cyclist crossing candidate was also excluded because the camera reconstruction replay diverged before the intervention.

The reviewed export contains 547 training decisions, including 544 weak labels that agree with base D1. The three supported corrections cover a short creep after a stop. They supply no measured correction for entering a junction, recognizing the right signal or yielding to a crossing rider. A three-second result cannot establish a continuous arrival. The evidence does not justify spending the remaining fit budget. [Export and verification receipt](../../docs/results/d1-original-harness/reviewed-dataset-v1.json)
