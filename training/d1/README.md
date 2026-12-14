# Post-training the native D1 driving policy

[Run the R850 reference driver](../../docs/r850.md#run-the-reference-driver) · [Halo R850 training and evaluation](https://github.com/flrngel/halo/tree/codex/ft-hf-westward-r850/competition/westward) · [Development log](INCUMBENT_RETURNS.md)

Use the default checkout for R850. [Prepare a research profile](../../research/README.md) to run an earlier controller. The notes below describe earlier experiments. Some require historical recordings and intermediate checkpoints that are absent from this source release.

The historical single-frame training experiment started from simulator commit `3969c70`. Its parent-line driving implementation completed the Burnside Bridge to Nike commute. D1 receives the original 864 × 360 camera mosaic and ego-forward reconstruction, vehicle and route state, and the currently feasible named trajectories. It selects one trajectory. The original controller turns that choice into pedals and steering. In the historical experiment D1 answered a separate question when holding was compulsory. The temporal harness records a guard decision at that point.

## Local Nike drive on 0.13.308

R850 reached the Nike entrance radius in **2,245.967 simulated seconds**. It missed the 1,800-second objective by 445.967 seconds. The comparison uses route 2, moderate traffic, seed 61583 and frame zero on Burnside Bridge. All three completed runs recorded zero collisions, contacts, people hit, red-light crossings and off-road time. Each row represents one selected run on the same development route.

| Driver | Arrival | Time saved against V4 |
| --- | ---: | ---: |
| Halo V4 | 56 min 54.8 s | — |
| Prior local completion R17 | 38 min 37.2 s | 18 min 17.6 s |
| Local R850 | 37 min 26.0 s | 19 min 28.8 s |

The backbone was LiquidAI D1-2B in MLX 4-bit format. The R17 maneuver head was byte-identical across the R17 and R850 runs. The R848 checkpoint combined a learned correction to D1's crawl and proceed scores with learned camera forecasts and steering preview. R850 ran those weights with a three-lamp check for a passing car braking beside the hood. Only the onboard cameras, vehicle instruments and preloaded navigation geometry were available to the policy. Offline instructor labels used physical replay on separate traffic. The map came from the simulated road network. Seed 61583 informed debugging and was excluded from fitting. This run cannot demonstrate generalization or attribute the time gain to a single model change.

The first receipt stopped at 1,800 s, 11,430.297 m traveled and 3,012.062 m remaining. The recorder restored the same simulation by replaying the original commands, checking camera observations and reinstating the model state. All 9,000 original control records matched the prefix of the extended recording. The car then entered the 10 m goal radius at 15.9 mph. Parking was outside the task. The audit retained the failed time check. Across 11,230 control intervals the driver made 3,771 D1 queries, retained a D1 choice 4,478 times, and had only a mandatory yield available 2,981 times.

Of the 525.0 seconds below 1 mph, 457.8 seconds occurred with only yield available. Just 15.8 seconds combined a nonmandatory decision with neither a detected red or amber nor a front gap below 8 m. These readings describe the driver's estimates. They cannot establish how much of the delay could safely be removed. On the same simulator, the alternative R849 stopped behind a queue at 9.966 km and failed to arrive within 2,400 seconds.

[Verified clocks, hashes and distance splits](../../docs/results/d1-original-harness/local-nike-61583.json) · [Training rounds](INCUMBENT_RETURNS.md) · [Camera runtime](CAMERA_ACCELERATION.md)

The local archive `artifacts/d1-local-nike-61583/d1-nike-61583.zip` contains the 14 policy shards, receipts and reproduction instructions. The simulator checkout excludes local weights and recordings from version control. To audit the retained sensor journal with the checkpoint, pass the movie, checkpoint directory and report path to `training/d1/nike_goal.py`. Keep the matching journal, camera ZIP and receipt next to the movie. A late arrival returns exit status 1 even when all safety checks pass.

## Local V5 on 0.13.150

The 72-row V4 training set had no measured correction from yield to proceed in the two-choice menu. Its slowest successful example of proceeding in that menu was at 4.81 mph. We added 24 observed releases, four close-obstacle holds and one measured release. Of five planned action comparisons, two could not reproduce an available intervention. The other three had clean three-second outcomes and improved progress. One fell on training roads and two fell on validation roads. Evaluation data never entered the fit.

We trained six heads locally. Training the original visual representation with three different imitation weights kept both validation errors. A wider image kernel with lateral proximity, front clearance, pavement and visibility features corrected both. The selected model, `context-60`, uses 60% demonstrated action and 40% native D1 probability for the new retained releases. There are 225 learned scalar coefficients in the full head. The backbone, candidate generator, mandatory holds and vehicle controller are unchanged.

| Measurement | Halo V4 | Local V5 |
| --- | ---: | ---: |
| Validation choices | 23/25 | 25/25 |
| Previously inspected seed 29443 | 41/42 | 41/42 |
| SW Barnes Road distance in 12 s | 56.00 m | 64.07 m |
| Time below 1 mph | 1.8 s | 0.2 s |
| Time with positive brake input | 2.6 s | 2.2 s |
| Model yield selections | 2 | 3 |

Both checkpoint runs used the same simulator, traffic seed 61583, route 2, moderate traffic and frame 94380 of the archived trip. Camera hashes, instruments, rendered model views, state and query matched through the first different action at frame 94440. V4 assigned 49.73% to proceeding and V5 assigned 78.84%. Both runs recorded zero contacts, pedestrian hits, collisions, red crossings and off-road time. V5 still selected yield on three other menus and ended at 19.62 mph versus 22.40 mph. This one comparison cannot establish commute-wide gains or an arrival. The missed junction approach on seed 29443 also remains.

The local replay of the V4 training recipe matched the original H100 tensors within 1.5e-8. For V5, the initial Torch reproduction agreed on choices but differed in probability by up to 0.000142. Tighter convergence for the lane kernel reduced that difference to 0.00000215. The staged Torch model and optimizer converged in 386 CPU steps with the same 168 choices as the final local checkpoint. No paid job, full Halo trainer run, publication or replacement of the V4 submission took place.

[Data and fitting commands](LANE_DECISIONS.md) · [Selection, CPU parity and driving evidence](../../docs/results/d1-original-harness/local-v5.json) · [Reviewed forks](../../docs/results/d1-original-harness/lane-forks.json)

## Clear-road braking in 0.13.149

Two 12-second branches of the recorded Halo V4 commute compare 0.13.148 with 0.13.149. We replayed earlier controls to restore the physics, warmed the camera tracks for three seconds and let the same Halo V4 checkpoint drive independently. Both arms used route 2, moderate traffic and seed 61583. Camera bytes and instrument samples matched through the first control change in each pair. Distances are odometer changes during the window.

| Start frame and road | Distance before → after | Time below 1 mph before → after |
| --- | ---: | ---: |
| 94380 · SW Barnes Road | 3.59 → 56.00 m | 9.0 → 1.8 s |
| 146040 · Connecting ramp | 1.52 → 10.51 m | 10.4 → 2.2 s |

On Barnes Road the model repeatedly selected yield with open pavement ahead. After 0.4 seconds of consistent camera and swept-path evidence, the new query describes the visible distance and distinguishes adjacent traffic from a blockage. D1 retains both choices. Losing the evidence immediately prompts a fresh decision or a mandatory hold.

On the ramp a weak, windshield-sized car detection repeatedly seeded an estimated gap of 3.07 m. The new filter checks for strong pavement evidence across all three forward lenses before rejecting such a box. A real close vehicle or ambiguous segmentation prevents this rejection when the central masks or additional boxes support the obstacle. The ramp still has ambiguous side clearance. The updated car reached only 2.57 mph there.

No contacts, people hit, collisions, red crossings or off-road time were recorded in these branches. These selected windows do not establish a route-wide improvement. The continuous Halo V4 completion and the competition package remain pinned to 0.13.148. [Window measurements](../../docs/results/d1-original-harness/clear-road-61583.json) · Local film `artifacts/d1-clear-road-61583.mp4`.

## Halo V4 on the matched harness

This comparison changes only the adapter. Both recordings start from frame zero of simulator commit `9ed7ed7`, version 0.13.148, on route 2 with traffic seed 61583. Navigation, guard, planner, perception and vehicle controller were shared. The earlier local V4 completion was excluded from the comparison.

| Metric | Unmodified D1 | D1 + Halo V4 |
| --- | ---: | ---: |
| Validation agreement | 8/10 | 10/10 |
| Previously inspected traffic seed 29443 | 25/28 | 27/28 |
| Distance at 2,381 simulated seconds | 9,352.425 m | 9,503.167 m |
| Terminal distance | 9,352.425 m | 14,427.712 m |
| End of drive | Stalled on SW Barnes Road | Reached Nike entrance |
| Fresh D1 choices | 5,084 | 6,895 |
| Guard holds | 3,259 | 4,432 |
| Contacts / people hit / red crossings / off-road seconds | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

Halo ClassificationTrainer fit 167 coefficients on the 72 V3 training observations, starting at zero. The backbone stayed frozen. Fresh feature extraction from 110 RGB images matched the native calibrated probabilities. Three scoring passes changed only the order. The adapted readout improved two cautious restarts and still yielded too early on a junction approach. The single H100 job used $0.04093162 of Modal credits.

The first different maneuver occurred after 56.6 seconds. All 284 observations through that decision matched. Stock D1 chose to proceed and the adapter chose to creep. Later scenes diverged. On 445 of the final 450 baseline ticks only a hold was allowed. This result measures the downstream effect of the adapter on a development seed. It does not show that the adapter directly overruled a stop.

[Paired audit](../../docs/results/d1-original-harness/halo-v4-61583.json). The historical V4 package is `artifacts/westward-halo-v4.zip`. Its model directory contains the adapter, whose SHA-256 is `f3f37ea4b4da51bbde5657516139ca13edad274e210a7e432cd5cc9a0eae5756`. Extract it under `artifacts/westward-halo-v4` and use a new recording directory for each replay.

```sh
RUN=$(mktemp -d)
node scripts/nike-commute/record.mjs "$RUN/base/drive.mp4" --seed 61583
node scripts/nike-commute/record.mjs "$RUN/trained/drive.mp4" --seed 61583 --checkpoint "$PWD/artifacts/westward-halo-v4/model"
python3 training/d1/compare_commute.py "$RUN/base/drive.mp4" "$RUN/trained/drive.mp4"
```

## V4 recovery on traffic seed 61583

**The second V4 departure reached the Nike entrance.** The car traveled 14,427.71 m from Burnside Bridge on route 2 in 3,414.78 simulated seconds. The trip started with 98 traffic participants at moderate density. It stayed in a single episode from frame zero through physics tick 204,887. The goal requires the correct road segment and less than 10 m to the entrance. The car entered at 14.2 mph. Parking was outside the task.

| Run on seed 61583 | Version | Odometer | Terminal event |
| --- | --- | ---: | --- |
| Previous best of four, local V3 | 0.13.146 | 9.506 km | Stalled at the ramp |
| V4 with the NPC passing fix | 0.13.147 | 11.109 km | Stalled during the turn onto SW Walker Road |
| Same V4 weights with the turn fix | 0.13.148 | 14.428 km | Nike entrance reached |

The recorder verified all 17,074 camera and command intervals. D1 made 6,895 fresh choices. New and continued model choices accounted for 12,642 control intervals. The guard required a hold on the other 4,432. There were zero interventions, ego contacts, collisions, people hit, red crossings or off-road seconds. The signal log recorded 37 green crossings and one amber crossing. The audit covers recorded events. It cannot establish that every camera interpretation was correct.

### What changed

1. **Restart decisions.** The 4-bit D1 backbone stayed frozen. The local fit reused the 72 V3 examples from seeds 8421 and 17389. A separate output head learned from the 20 yield-or-creep decisions, including six measured corrections. It combines the D1 image representation with visible pavement, occlusion, gap and signal evidence when side visibility is limited below 1.5 mph. On the same archived green-light image at frame 174900, the probability of creeping rose from 37.5% to 68.8%. The red-light example still yielded. Validation stayed at 10/10 and the previously inspected seed 29443 stayed at 27/28.
2. **Traffic.** NPCs now check for room to return before passing near a lane taper. The old traffic could trap the ego beside a vehicle trying to return through a narrowing gap. This fix changes how traffic evolves on the same seed.
3. **Intersection clearance.** The windshield range caused a stationary opposing queue to block every forward action even though the car was turning away. During an already committed turn the planner checks an extended steering arc against a stationary vehicle reconstructed from multiple views. A clear arc can offer a 1 m/s turn. The ordinary stop-line, pedestrian, road and moving-object checks still apply. D1 chose to advance nine times and wait four times on these offers.

The two V4 drives first issued different commands at frame 161940, at 11.109 km. Camera sheets and instrument samples matched through that observation. Some reconstructed model inputs differed earlier. Seed 61583 was used to diagnose failures and was excluded from weight fitting. This result measures the combined system on a development seed. It does not isolate the contribution of training or estimate an unseen-seed completion rate. No additional paid GPU credits were used.

### Reproduce the local fit and drive

Unpack the local archive `artifacts/d1-local-v4.zip` into `$RELEASE`. It includes the reviewed dataset, fitted head and evidence. Use the recorder Python environment described below. The drive command loads the bundled head. The last command optionally refits it to a separate directory.

```sh
node scripts/nike-commute/record.mjs "$OUTPUT.mp4" --checkpoint "$RELEASE/checkpoint" --seed 61583
python training/d1/compare_commute.py "$OUTPUT.mp4"
python training/d1/fit_maneuver_head.py "$RELEASE/dataset" "$NEW_CHECKPOINT" --restart
```

The [drive receipts](../../docs/results/d1-original-harness/nike-recovery-61583.json) include both V4 attempts, checkpoint and video hashes, and the replayed restart decisions. In the 8× movie, the ramp release is near 4:59, the turn near 5:37 and the entrance near 7:07.

## Local D1 maneuver head

The local V3 archive at `artifacts/d1-local-v3.zip` contains `dataset/`, `checkpoint/` and the paired driving receipts under `evidence/`. The checkpoint is a small trained output layer for the pinned 4-bit D1. The normal recorder accepts its directory through `--checkpoint`. The default driver loads base D1. Run from the repository root with the cached model available.

```sh
node scripts/nike-commute/record.mjs "$OUTPUT.mp4" --checkpoint "$RELEASE/checkpoint" --seed 51047 --route-start-m 9608
```

The previous local fit applied one change to the last normalization layer for every scene. Its validation agreement rose from 8/10 to 9/10 but separate-seed agreement fell from 25/28 to 23/28. Three wait labels lost agreement. V3 learns separate residual choice logits from the normalized D1 answer-slot embedding and four onboard features. The readout is part of D1's System One forward pass. Guard behavior, path generation and the low-level controller are shared by both drivers. [Dataset and loss](CONTRAST_DATASET.md) · [Additional interventions](../../docs/results/d1-original-harness/decision-fork-review-v3.json)

The 72 training examples include 10 measured corrections. Of those 72 examples, 54 cover the five choice sets with a measured correction. The remaining 18 check preservation of the original behavior. The 10 validation and 28 separate-seed examples are unchanged from V2. These are development scores. Selecting the model on local data provides no estimate of competition-scale fine-tuning performance.

To fit again, use the recorder Python environment with SciPy, MLX-VLM 0.8.1 and the pinned MLX model. Training needs only the unpacked dataset. To rebuild the data from logged episodes, supply the V2 export, original corpus, and the additional measured branch folder in the order below. The review binds branch files by SHA-256.

```sh
python training/d1/contrast_data.py "$V2" "$CORPUS" "$NEW_FORKS" \
  docs/results/d1-original-harness/decision-fork-review-v3.json "$NEW_DATASET"
python training/d1/fit_maneuver_head.py "$NEW_DATASET" "$NEW_CHECKPOINT"
```

For an independent paired drive, start the local Vite server and supply its URL. The positional arguments after the checkpoint are traffic seed, start in route metres, duration in seconds and a new result path. Each driver starts from rest, receives live camera frames and instruments, and controls the vehicle through the normal planner. The evaluator compares initial traffic, instruments and each policy input through the first changed control. It records post-divergence traffic safety and progress separately.

```sh
python training/d1/paired_drive.py "$URL" "$RELEASE/checkpoint" 51047 9608 45 "$RESULT"
```

### Local result on December 5

**GO for low-speed restarts on the tested Nike route sections.** The reloaded head kept all 33 previously correct development decisions and corrected four of five errors. Validation increased from 8/10 to 10/10, and seed 29443 increased from 25/28 to 27/28. All four gains were restarts. A junction approach remained wrong. [Scores, driving results and hashes](../../docs/results/d1-original-harness/local-maneuver-head-v3.json)

Both drivers started from rest in moderate traffic on simulator 0.13.146. Each pair had identical initial traffic and matching policy inputs up to and including the first different maneuver. At 2.8 s and 24.2 s respectively, base D1 yielded and the learned head chose to creep. The two traffic seeds were absent from fitting. Both drives cover the same corridor, including roads represented in development data.

| Seed and route start | Duration | Route progress, base → V3 | Time below 1 mph, base → V3 | Model calls, base → V3 |
| --- | ---: | ---: | ---: | ---: |
| 51047 at 9,608 m | 45 s | 258.2 → 321.1 m | 10.2 → 2.0 s | 97 → 91 |
| 73139 at 9,423 m | 60 s | 35.7 → 85.0 m | 36.4 → 5.2 s | 51 → 144 |

All four runs finished their time windows with zero collisions, contacts, people hit, red-light crossings or off-road time. On 51047, minimum camera-estimated time to contact fell from 2.09 to 0.28 s while the minimum vehicle body gap measured by the simulator increased from 0.15 to 1.01 m. The two minima can occur at different times. On 73139 the measured minimum gap was 0.65 m for both. More progress came with more model calls overall. Time below 1 mph can include necessary stops.

In a separate three-second replay of the earlier cyclist regression at 6,486.53 m, both drivers yielded and issued identical commands on all 15 control steps. At closest approach they passed within 0.296 m at 0.707 m/s. The previous normalization fit reached 1.290 m/s there. The replay used the original recorded input at onset and live camera rendering thereafter.

An earlier 51047 experiment on 0.13.145 recorded one candidate collision and mismatched initial images. It is excluded from the comparison. The paired evaluator now starts each arm in a fresh page. Two archived collision traces also exposed insufficient separation between Southwest Park Way and OR 217. The shared simulator now uses an estimated bridge profile. Replaying both traces through the previous impacts gave zero collisions. The precise cause of the excluded run's impact is unconfirmed.

These short runs establish a local restart improvement. They leave end-to-end arrival, STOP-sign handling, performance on other roads and overall safety unresolved. This local phase used no paid training.

## One Halo fit and four Nike departures

**None reached Nike.** The local V3 head traveled farthest, with 4.94 km remaining. The final Halo checkpoint covered the most distance in the first 550.8 seconds, the longest interval shared by all four drives. It also lost three previously correct pedestrian waits in the separate-seed examples. Base D1 remains the default. [Training receipts, scores, video hashes and stop analysis](../../docs/results/d1-original-harness/halo-nike-61583.json)

| Driver | Separate-seed matches | Distance in 550.8 s | Below 1 mph in 550.8 s | Calls in 550.8 s | Distance at stop | Road at stop |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Base D1 | 25/28 | 1.495 km | 243.8 s | 864 | 1.495 km | W Burnside Street |
| Local V3 head | 27/28 | 2.059 km | 166.8 s | 1,071 | 9.506 km | Connecting ramp |
| Halo step 9 | 23/28 | 2.092 km | 163.0 s | 1,102 | 5.019 km | W Burnside Road |
| Halo step 18 | 24/28 | 2.119 km | 160.6 s | 1,097 | 7.788 km | SW Barnes Road |

The H100 job used $0.295 in Modal credits. After a one-update save and reload check, Halo started from upstream D1 and trained all 1.918 billion parameters for one epoch on the same 72 V3 examples. Both native reload probes reproduced the maneuver logits exactly for the single query checked. Both saved checkpoints were downloaded, verified by hash and converted to 4-bit MLX. Step 9 preserved all eight originally correct validation choices. Step 18 preserved six and corrected two. The validation rule favored preservation and selected step 9 before scoring the other splits. Step 18 was also driven for diagnosis. Seed 29443 supplied the 28 previously inspected development examples.

Each driver started at Burnside Bridge with 14.45 km remaining on route 2, using fresh traffic seed 61583 and moderate density. The audit checked the camera and model inputs through each pair's first different control. Each run continued independently without a reset or a branch until the vehicle traveled less than two metres over 90 seconds. All four recorded zero collisions, contacts, people hit, red crossings and off-road time. A single seed on familiar roads cannot establish general safety.

The last 90 seconds show two different limits. At step 9, D1 chose yield on 43 of 59 queries. The car held a model-selected yield while creep was available for 387 of 450 control ticks. At step 18, the planner forced a hold on 121 green-light ticks. Its estimated bus footprint blocked both proceed and creep on 119 of them. At 29:00 of simulated time, a second track labeled truck blocked reverse. The operator reference showed one nearby bus and a car behind. The reference is available only for evaluation. D1 received no query at that instant because only yield was allowed.

To score already exported weights and audit a pair of recordings, run from the repository root with the recorder Python environment. Use a new path for the selection report. Keep each MP4 beside its original JSONL, result JSON and input ZIP.

```sh
PYTHONPATH=. python training/d1/select_checkpoint.py "$V3" "$MID_MLX" "$FINAL_MLX" "$REPORT"
python training/d1/compare_commute.py "$BASE_MP4" "$CANDIDATE_MP4"
```

## Focused maneuver dataset

The local V2 archive is `artifacts/d1-driving-decisions-focused-v2.zip`. It contains camera-conditioned corrections with measured three-second comparisons and selected safety decisions. The [dataset card](FOCUSED_DATASET.md) describes the split, target distributions, sampling and limits. [Branch review](../../docs/results/d1-original-harness/decision-fork-review-v2.json) · [Export and frozen D1 checks](../../docs/results/d1-original-harness/focused-dataset-v2.json)

Use the recorder Python environment with SciPy, the cached MLX D1 revision and the archived episode corpus. The review file binds each accepted comparison to the original measured file. A new capture needs a fresh review if the file changes. To collect comparisons, supply a JSONL file with one job per line containing the episode directory relative to the corpus, the decision frame and the alternative action. The review contains the exact jobs under `reviews[].job`. Use a local Vite server for the recorder.

```sh
python training/d1/branch_decisions.py "$URL" "$CORPUS" jobs.jsonl "$FORKS"
python training/d1/focused_decisions.py "$CORPUS" "$FORKS" \
  docs/results/d1-original-harness/decision-fork-review-v2.json "$DATASET"
python training/d1/check_focus.py "$DATASET" frozen-check.json
```

The local trainer reads the dataset directory. The Halo entry points read only its `train` directory. Both consume the exported target distributions and sample weights. The frozen check uses the full training gradient at one layer. Its scope differs from a Halo fit with shuffled minibatches.

## Historical V1 review

The following commands reproduce the original candidate export and its earlier review.

```sh
python training/d1/decision_dataset.py "$CORPUS" /path/to/d1-driving-decisions-sft-v1
python training/d1/review_decisions.py /path/to/d1-driving-decisions-sft-v1 \
  docs/results/d1-original-harness/training-correction-review.json /path/to/d1-driving-decisions-reviewed-v1
```

Use `artifacts/d1-driving-decisions-reviewed-v1.zip` for inspection. The review covers all 44 proposed corrections in the original 588-row training split. Every retained change has a measured three-second comparison from the same driving state. The validation and test splits contain 573 and 685 decisions. They still measure agreement with the original labeling rules. The reviewed evidence is too narrow to justify the budgeted fit. [Failure review](FAILURE_REVIEW.md) · [Original dataset card](DECISION_DATASET.md) · [Original input checks](../../docs/results/d1-original-harness/decision-dataset-v1.json)

## Temporal driving data

A control exposure lasts 200 ms. A decision interval spans the exposures for which one intent remains valid. Recorder results report the actual number of D1 calls and their effective rate. The legacy `decisionHz` field is the 5 Hz control sampling rate. At a new model decision the input includes the camera mosaic, reconstructed road, up to six relevant tracks, past observations, the previous maneuver and the reason for reconsidering it. Each track includes its camera views, center, unsigned body axis, observation age, motion estimate and evidence weights. A body axis has 180-degree ambiguity. The near, middle and far bands cover the central 3.6 m forward strip and distinguish directly observed pavement, sidewalk, occlusion and recently observed pavement. Their weights reflect range and age; they are heuristic evidence estimates. A remembered road surface alone cannot establish a clear path.

```sh
python training/d1/episodes.py drive.jsonl /path/to/new/episode
python training/d1/pair.py /path/to/episode /path/to/alternative --frame 0
```

* `events.jsonl` contains one onset per intent, its pre-action input, feasible alternatives, reason for renewal, action authority and the recorded choice. Verified PNGs in `images/` are the exact pixels from actual D1 calls.
* `observations.jsonl` and `cameras.zip` retain every pre-action sensor exposure. `controls.jsonl` holds the matching post-step commands separately.
* `outcomes.jsonl` scores each full intent and its fixed three-second continuation. It records progress, contacts, crossing on red, off-road time, low-speed duration, acceleration and available sensor-based gaps. A truncated horizon is marked incomplete. Low speed can include a lawful stop.
* Each manifest records the source hashes and route/traffic seed group. Keep all branches and overlapping windows of a scenario together when splitting a multi-episode dataset.

For a paired experiment, run `scripts/nike-commute/record-model.py` twice from the same starting state with the same model and traffic. Pass `--initial-alternative MANEUVER` to the second recording. The original feasible-path guard also applies to the intervention. After the first intent, both runs use the normal policy. The comparison checks the input image, complete state and question, prior control history, scenario, weights and outcome horizon. Its report preserves both outcomes for review. An executed choice or extra distance alone does not create an SFT label. The supervised exporter above converts eligible intervals from this collection format into native training rows.

To intervene at an existing model decision later in a trip, pass `--branch-from drive.mp4 --start-frame FRAME --seconds 3.2 --initial-alternative MANEUVER` to the native recorder. This restores the original sensor and decision history up to the onset. The first decision uses the verified archived camera exposure and must match live replayed instruments. Subsequent camera exposures are freshly rendered after the intervention. Build the alternate episode, then use `pair.py` against the primary episode. Both cases must share the pre-action pixels, structured state, question and prior controls. The effect is measured using the next three seconds of actual closed-loop driving.

## Multiple traffic seeds

Run one recorder at a time to share the existing process-tree memory budget. Each seed starts from Burnside Bridge and runs to the Nike entrance or a terminal failure. An unsuccessful drive stays in the dataset.

```sh
for seed in 17389 29443 8421; do
  mkdir -p "$CORPUS/$seed"
  HF_HUB_OFFLINE=1 node scripts/nike-commute/record.mjs "$CORPUS/$seed/drive.mp4" --seed "$seed"
done
python training/d1/corpus.py "$CORPUS" --train 8421 --validation 17389 --test 29443
```

The corpus records route coverage by estimated kilometre and includes each scenario's camera, instrument and decision sequences. `scenarios.jsonl` indexes sustained stops, restarts, perceived signal releases, closing gaps, conflicts with vulnerable road users, crosswalks, occlusions, forced holds and lateral or reverse opportunities. Each encounter includes up to five seconds of context on either side. Brief observation dropouts of up to one second are merged within a tag. Start and end frames use the 60 Hz simulator clock, with an exclusive end. Context can overlap between tags. A selected lateral maneuver records a command. Its physical outcome is available in the following controls. Perception tags describe sensor estimates. They have no independent ground-truth label. All frames of a seed stay together in one split, including repeated waiting frames.

The evaluator independently replays the applied controls and writes `evaluator-traffic.jsonl` at every camera exposure. It checks ego motion every interval and nearby actor positions, identities and light aspects against the recorded reference snapshots. If the server-side JavaScript engine diverges, it repeats the replay in the recording browser and validates the same anchors. The file contains physical actor poses, signal aspects and nearby mapped stop-control nodes in ego coordinates. An object within range may be occluded. A stop-control node is a map annotation and does not establish visibility or a recognized sign. These evaluator records are excluded from all observation and model-input files. `evaluator-cases.jsonl` indexes stopped exposures where the aligned, on-route lights agree on a phase near the stop line, including green phases left unresolved by perception. It also indexes fallen people in the forward corridor and mapped stop controls ahead. Each case has a camera context range and its physical evidence. A green signal alone does not label a safe maneuver.

When a primary run ends before Nike, `route_sections.py` can collect its remaining geography with the same model and seed. It launches independent episodes on the original path, initially 35 m upstream of the obstruction. A branch that fails to add 100 m can trigger a new scene 75 m beyond the previous maximum. The section report lists each intervention, uncovered distance, terminal outcome and split. The primary arrival result always comes exclusively from the uninterrupted bridge departure. The combined `route-coverage.json` lists every episode by split and supplies leave-one-seed-out folds for training on two traffic seeds while evaluating the third. All related temporal windows and intervention branches inherit their parent's seed. The ego starts at rest, traffic is freshly seeded and the route estimator starts from that section's pre-trip itinerary.

```sh
python training/d1/route_sections.py "$CORPUS" --seed 17389 --split validation
```

Evaluator traffic rows also describe the separated rider and bicycle after a fall. Contact events identify the responsible vehicle and the person involved, with post-control timing explicit. This allows a trainer to distinguish encountering an existing incident from causing one.

Three primary attempts produced 12,266 camera/control pairs and 5,387 decisions or compulsory holds. All three stopped before the entrance. A dismounted cyclist, an unresolved signal indication and a blocked-junction hold appeared in the three terminal scenes. [Primary seed results and source hashes](../../docs/results/d1-original-harness/multiseed-primary.json)

After collecting the primary and independent route sections, run `python training/d1/spatial_density.py "$CORPUS"` to index the exact camera windows in each 25 m stretch. The evaluator uses physical route position only for this offline index. Each bin lists frame ranges, model calls, and camera exposures moving at least 1 mph. `geography.json` gives per-seed and cross-seed coverage. A bin can be observed briefly or only while stopped. With the local simulator running, use the native recorder Python environment to run `python training/d1/capture_gaps.py "$CORPUS" --url http://127.0.0.1:5173`. Each previously empty approach bin gets an independent eight-second D1 recording at its midpoint. Bins entirely within the entrance tolerance are excluded. `spatial-probes.json` lists these clips and their original seed splits separately from arrival trials.

## Historical reproduction data

Use the original recorder JSONL, its adjacent result JSON, and its matching camera JPEG archive. Use the Python environment from `scripts/nike-commute/record-model.py`.

```sh
python training/d1/build.py drive.jsonl drive.inputs.zip /path/to/new/dataset
```

The builder verifies the camera hash and reconstructs every selected pre-decision image against its archived RGB hash. It copies the exact structured input and ordered choice question. Post-step positions, contact counters and the operator's overhead view are excluded from model inputs. The original recorder uses a mapped route and geolocated road geometry.

The source is one uninterrupted, contact-free commute. The route is split by distance, with a 65 m buffer around validation and test boundaries. Maneuver supervision comes from actions D1 actually took. For hold explanations, an explicit binding vehicle/pedestrian conflict or stopping signal supplies a second source of supervision. Ambiguous cases retain the demonstration. This target measures the explanation of the planner's decision, not the accuracy of the planner's perception in the physical world.

## On the Mac

```sh
python training/d1/local_fit.py /path/to/dataset /path/to/new/run
node scripts/nike-commute/record.mjs /path/to/drive.mp4 --checkpoint /path/to/new/run/mlx4
```

The local fit updates the 2,048 existing weights of the language model's final RMSNorm. It caches the answer-slot activations from real image-conditioned D1 forwards. The vision tower, multimodal representation and tied option embeddings stay frozen. Candidate updates include a projection that preserves narrow maneuver score margins on training examples. Selection uses validation geography, prioritizes grounded hold explanations, and limits loss of maneuver agreement to one percentage point. The exporter writes a self-contained MLX checkpoint. The fit compares native predictions from the in-memory and disk-loaded candidate and evaluates both models on held-out road segments.

## Full-weight fit with Halo

Use the competition Halo checkout and the pinned upstream D1 weights in the private training volume. Archive upload includes only the training split. The GPU job verifies the upstream weights, runs a one-update save/reload check using the question types present in the training split, then starts one epoch from upstream D1. The full run also checks reloading before writing its receipt. For a different installation, run `fit.py` in the Halo Hopper image against a local copy of the upstream checkpoint.

A full fit also saves the model at the midpoint of its optimizer steps. Export `full/midpoint` and `full/checkpoint` separately and compare their driving at matched traffic seeds. The historical V4 final checkpoint crossed a moving red approach at 4.00 m/s despite its higher validation-pair score.

```sh
HALO_CHECKOUT=/path/to/halo modal run training/d1/modal_fit.py --train /path/to/dataset/train
python training/d1/export_mlx.py /path/to/retrieved/full/checkpoint /path/to/new/mlx4
```

Run `python training/d1/compare.py base.mp4 candidate.mp4 historical.mp4` on matched recordings to compare actual applied controls, distance and contacts. The report also counts exact matches between the historical and freshly recorded baseline inputs and decisions. Higher probability for the demonstration alone does not establish stronger driving.

## Recorded local result

The native MLX checkpoint reloaded with identical probabilities. The candidate matched all 269 held-out maneuver choices. Both models correctly explained 47 of 51 independently labeled holds. Across all 69 hold explanations, agreement with the combined supervision fell from 65 to 63. The two models applied the same 300 controls in the 60-second Burnside departure, traveled 344.36 m and recorded zero contacts. These results support keeping the original D1 as the default. The post-trained checkpoint can be loaded explicitly. [Dataset, weight identity, held-out scores and driving receipts](../../docs/results/d1-original-harness/local-post-training.json)

The temporal harness collected 126 decision intervals during a 60-second local departure with the upstream D1 checkpoint. It made 116 model calls across 300 control updates. The first matched alternative trial records three-second outcomes for proceeding and yielding. Its maneuver label is pending independent review. [Decision frequency, reconstruction errors and matched outcomes](../../docs/results/d1-original-harness/temporal-driving.json)

Across three moderate-traffic seeds, the original D1 stopped after 4.88, 2.07 and 1.35 km on uninterrupted bridge departures. Independent downstream episodes reached the Nike entrance for all three seeds. The 25 primary and downstream recordings and 13 independent eight-second probes contain 61,327 camera/control exposures, 735,506 instrument samples and 22,691 D1 calls. Each seed has observations in all 578 approach bins of 25 m. The final 4.35 m lies within the 10 m arrival tolerance. Of the camera exposures, 39,114 were moving at least 1 mph. At the recurring ramp stall, three exact-state comparisons measured an additional 0.69 to 3.47 m of route progress over three seconds when the first action was changed from yield to creep. The six paired interventions are indexed separately. Their maneuver labels await independent review. [Per-seed driving, spatial coverage and intervention results](../../docs/results/d1-original-harness/multiseed-coverage.json)

For offline demonstrations, `repair_browser_demonstration.py` restores a clean prefix and tests short steering and braking alternatives inside the camera browser. Near a turn it checks a new choice every four seconds, including two offsets of 0.46 m within the lane. Training requires a second replay of the controls from frame zero with `capture_demonstration_bus.py`. Use the resulting camera observations as inputs and future measured motion as labels. On training seed 11003 this recovered a drive that previously collided at 11.12 km. Independent replay reached the entrance at 14.44 km in 1,861.63 seconds with no recorded incident. This is an offline demonstration. Report D1 performance separately using its unassisted recorder.

Use `collect_recorded_maneuvers.py --event-windows` on an independently verified browser tape to include six seconds before a sustained indicator, a sharp turn or a restart. It also retains regular camera windows. The sampler saves the window-mask digest and verifies instruments and witnessed traffic against the source. The event itself is used only to choose training examples. At a camera decision, an actual three-second lane displacement can label an offered pass. On a 200-second training prefix, 658 captured exposures included 51 with an active indicator, seven with a lane choice and zero qualifying completed pass labels. An indicator is insufficient evidence to teach a pass.

Demonstration replay compares the car against the camera-aligned centre of its original itinerary lane before deciding which lane it occupies. The centre of a selected adjacent path is already shifted. On 658 identical training exposures, using that shifted centre misclassified all 55 confirmed adjacent-lane measurements. Correcting the reference increased the number of representable moving trajectories from 152 to 172 out of 420. The optional eight-second label records a lane only after consecutive later camera observations confirm its occupancy.

With `fit_action_values.py --outcome-basis`, four visual directions are estimated from training-set corrections to D1 at the same offered menu. The other four summarize observed visual variation. A fit on the short demonstration corpus improved agreement by two on 104 independent choices but introduced one newly unsafe release in the physical comparisons. It was rejected before a native drive.

The optional `--realized-returns` fit treats nearly identical paired driving outcomes as evidence for retaining D1's existing distribution. At 24 seconds the indifference interval is one metre. Larger signed differences teach the faster arm, and measured safety failures remain separate. In the short demonstration experiment, 384 of 473 usable advances changed later distance by less than one metre. The revised objective lost distance on validation and was withheld from a full drive.
