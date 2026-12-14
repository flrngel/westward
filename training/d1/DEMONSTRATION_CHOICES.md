# Training D1 on the choices it can actually execute

A driver can follow a safe three-second trajectory that none of the current camera planner's proposals describes. Teaching D1 to select the nearest option in every such situation would give it incorrect targets. This experiment first replays a separately verified moderate-traffic demonstration from frame zero. It compares each offered path with the actual displacement of the car over the next three seconds. The original eight cameras and vehicle instruments form the model observation. Future motion and simulator traffic are available only to the offline labeler and its integrity checks.

The labeler accepts a choice when its endpoint fits the demonstrated motion and it is separated from the next option. It keeps a record of unmatched trajectories, checks that the camera montage has the recorded hash, and rejects changed sensor packets, changed nearby traffic or an unsafe replay. The trainer further limits lateral error to 0.65 m. These are imitation labels. A progress gain is credited only on a separate trial that actually measured the outcome of both choices.

The native D1 model reads the usual camera montage and onboard reconstruction. The optional checkpoint adjusts its relative preferences among checked longitudinal actions using the visual answer-slot activation and features of each offered path. It supports menus of different sizes. It preserves the total probability assigned to longitudinal actions and cannot introduce a lateral selection. The existing trajectory and braking checks still run on each camera exposure.

Training uses two demonstration seeds. The third is reserved for validation and the fourth for the independent test. Separate camera-loop and physical action comparisons supply measured advances and unsafe examples. Reference decisions supply retention examples. The fit must improve agreement with the demonstrations, add measured progress, introduce no newly hazardous releases, and retain the reference anchors before export. A successful fit must reproduce its probabilities after loading the exported tensors. A focused native drive and the full commute test remain separate.

From the repository root, with the training Python environment active, build each training seed's observations before fitting the shared decision head.

```sh
node training/d1/physical_lanes/replay_demonstration.mjs "$SEED" "$CONTROL_TAPE" "$VERIFIED_RECEIPT" "$DEMO/$SEED-source.jsonl" 600
PYTHONPATH=. python training/d1/collect_demonstration_choices.py "$DEMO" --url "$LOCAL_SIMULATOR" --seed "$SEED"
PYTHONPATH=. python training/d1/fit_action_values.py "$DEMO" "$FEATURES" "$PHYSICAL_LABELS" "$PHYSICAL_MEDIA" "$ANCHORS" "$WESTWARD" "$REFERENCE" "$OUT" --loop "$CAMERA_CORPUS" "$CAMERA_LABELS"
```

Matching file versions matters. An earlier demonstration run used archived traffic code. Its ego instruments still agreed at 65 seconds, but the live browser had an extra vehicle in the rear camera's field of view. Those labels were excluded. The current builder imports the same traffic code as the browser and checks actor identities independently of the wheel and IMU samples.


For demonstrations longer than the capture window, use the training browser as the source of motion and traffic witnesses. The browser replays the complete tape, even if fewer labeled seconds are requested. At each decision, a one-second and a three-second target are integrated from future wheel and IMU samples. The last six seconds before an incident are also excluded. The receipt separates actual arrival from a safe partial drive. A second replay must reproduce the source instruments and nearby traffic before its camera examples can enter training.

```sh
PYTHONPATH=. python training/d1/capture_demonstration_bus.py "$CONTROL_TAPE" "$DEMO" --url "$LOCAL_SIMULATOR" --seed "$SEED" --seconds "$SECONDS_OF_LABELS"
PYTHONPATH=. python training/d1/collect_recorded_maneuvers.py "$DEMO" --url "$LOCAL_SIMULATOR" --seed "$SEED" --seconds "$(jq -r .seconds "$DEMO/$SEED-browser-receipt.json")"
```

An optional training target covers an expert approaching faster or slower than every offered path. The labeler integrates the car's own wheel and IMU samples at 0.2-second intervals and checks its one- and three-second positions against the recorded motion. It measures distance to the candidate lane at the same *location*, so a speed difference on a curve cannot by itself establish a different lane. All 15 positions must stay within 0.55 m of the spatial path. The direction of the speed difference must agree at one, two and three seconds. It excludes lane changes, imminent turns, occluded flanks, occupied crossings and a forward trajectory that crosses a required stop. A yield target also requires sustained measured deceleration. This supplies an action preference with lower weight than a matched trajectory. It awards no counterfactual travel distance.

The collector writes the additional samples to `motion.jsonl`. Pass `--motion-targets` to the longitudinal trainer to include them, retaining at most one label per seed and frame. The ordinary measured-return and safety evaluations still run on separate traffic seeds.

The seed-consensus experiment fits five D1 preference heads. Each omits a different group of training traffic seeds. They read the same answer-slot activation, checked paths and vehicle observations. A disagreement between heads preserves the reference distribution. The exported weights must reproduce the fitted probabilities for every validation and independent example. The report separates exact reference-label retention from eligibility for a real drive. An earlier stop at a pedestrian crossing, or movement of at most 0.15 m that still leaves the front bumper behind a red stop line, is recorded explicitly. An unresolved change prevents a driving comparison. Native camera rolls and the scored commute remain separate tests.

The event sampler places separate camera windows around indicated passes, restarts, turns and steady travel across the whole drive. Its receipt includes the number of exposed frames and a digest of the sampling mask. The independent loader recomputes both. Ordinary time windows and event windows can cover the same decision. Run `python training/d1/merge_demonstrations.py OUTPUT EVENT_CORPUS REGULAR_CORPUS` to keep one example per seed and frame. The first schedule takes precedence. Each schedule must have the same independently verified full control tape for that seed, and the loader checks the source tape hash. Each saved model image retains its own pixel hash. Seeds remain separate for training, validation and testing.

An eight-second lane occupancy target records transitions visible in the subsequent camera and instrument history. This target lives outside the model input. A completed expert pass can be absent from D1's current safe menu, so a future lane occupancy is never treated as permission to change lanes.

The optional extended training set uses two additional traffic seeds (152003 and 152009). The validation, independent test and scored commute assignments stay unchanged. Run the browser search from frame zero, independently replay its complete tape, and capture the onboard examples on each new seed. Use `merge_demonstrations.py --extended` only for a capture schedule that covers all six drives. A missing drive, a partial arrival or a different tape prevents training from that schedule.

When extending a clean browser demonstration toward a turn, the offline search shortens its next rollout as soon as the car could reach the turn within the long rollout and its braking distance. A fixed 42 m trigger previously allowed a twelve-second search step to enter a sharp turn before any slower steering option was considered. This change applies only to collecting demonstrations. All resulting controls are replayed separately from frame zero before the images can enter training.
