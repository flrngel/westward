# Low-speed choices beside traffic

The V5 experiment extends the V3 examples used to train Halo V4. It adds examples only when the native menu contains yield and proceed. No other menu, camera processing, control limit or planner choice changes. The D1 backbone remains frozen.

- A correction needs two clean three-second branches from identical starting conditions. The intervention changes the first action. D1 controls both continuations. We keep the actual warmed input, which can have different camera track identities from the archived drive. Its original choice, query and available paths must still agree. A release must gain at least 0.5 m with at least 3 m of forward clearance and 0.75 m of person clearance.
- Retention examples keep an executed choice with a clean continuation. Low-speed releases require adjacent traffic, visible pavement, no relevant crossing or stop, at least 7 m of progress and space ahead for the next three seconds. Holds require evidence of a close obstacle or person. These are conservative imitation labels. They do not establish which action was optimal.
- Camera pixels, reconstruction, instruments, navigation and feasible actions are available at inference. Traffic geometry and future outcomes are used only for offline review. No evaluator or episode data goes into the D1 prompt or fitted representation.
- The validation roads and the 35 m buffer come from V3. Training uses seeds 8421 and 17389. Seed 29443 is a previously inspected diagnostic. Seed 61583 is reserved for driving comparisons. Neither contributes gradients. Consecutive views of the same encounter are not independent examples.

The scope is a simulated commute. Short continuations cannot establish full-trip completion or real-world safety. The existing V3 dataset card describes the unchanged prefix of each split.

## Local fitting and reproducibility

Run from the simulator repository with the pinned D1 MLX environment (Python 3.12, mlx-vlm 0.8.1, SciPy and safetensors). Use the Westward directory from the frozen V4 kit or Halo checkout 03c914c510fe8656e93fbb1936d0e1b4064bab9c. Set RUN to a fresh working directory containing the reviewed forks. The recorded branches are local experiment artifacts. The comparison hashes in the review ledger intentionally bind the exact trials.

```sh
export PYTHONPATH="$PWD:$PWD/training/d1"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
W="$PWD/artifacts/westward-halo-v4/code/competition/westward"
V="$HOME/.cache/self-drive/training/halo-v4-61583"
D="$HOME/.cache/self-drive/datasets"
RUN="$HOME/.cache/self-drive/training/d1-local-v5-20261207"
python training/d1/lane_decisions.py "$D/d1-driving-decisions-v3" \
  "$D/d1-nike-multiseed-0.13.143" "$RUN/forks" \
  docs/results/d1-original-harness/lane-forks.json "$RUN/dataset"
for split in train validation test; do
  python "$W/extract.py" "$RUN/dataset" "$RUN/dataset/features/$split" "$split"
done
python "$W/audit_inputs.py" "$RUN/dataset" "$RUN/dataset/features"
```

Once the features exist, repeat only the following fit in a fresh output directory. All six fits use the same frozen D1 activations. The optional CPU parity check needs PyTorch, Transformers, datasets, PyYAML, NumPy, SciPy and safetensors. No Modal account or remote trainer is used by either command.

```sh
python training/d1/local_lane_fit.py "$W" "$V/features" "$V/westward-d1-halo-v4" \
  "$RUN/dataset" "$RUN/fits"
python training/d1/check_lane_recipe.py "$RUN/fits" "$RUN/dataset" "$RUN/precise-cpu"
```

The first three fits vary the share of demonstrated releases in the new imitation targets (20%, 40%, 60%). The other three use the same mixtures with a wider visual kernel and separate measurements of lateral proximity, pavement, visibility, signal and front clearance. The original readout remains active for all other menus. Earlier checkpoints retain their original encoder. No threshold forces a maneuver.

Candidates must fit the training decisions and retain every correct validation choice from V4. The primary rank is validation errors. The tie-break is the mean of the two class-specific negative log likelihoods on added validation rows. Lower is better. There is only one additional hold in that partition. This is a selection metric with high uncertainty. The traffic-seed diagnostic is scored after selection and is never used as a gradient source.

The selected checkpoint is the directory named in `fits/results.json`. Supply it to the simulator recorder with `--checkpoint`. The portable recipe is under `fits/halo`. Its `features/train` contains the final ordered inputs and soft targets. Use that directory tree unchanged, including its encoder, when running the trainer inside a compatible Halo environment. The later command is `PYTHONPATH="$HALO_ROOT" python "$BUNDLE/competition/westward/train.py" "$NEW_MODEL" --data "$BUNDLE"`, where BUNDLE points to the extracted recipe root. The CPU parity check runs the exported model and optimizer with shuffled full batches. It does not instantiate Halo's trainer or predict GPU bitwise identity.

### Native D1 continuation

The scripted lane follower and a native D1 driver can reach different outcomes from the same decision. The native comparison replays a recorded camera prefix to the earliest eligible decision per traffic seed and section. It requires identical raw camera pixels, model montage, query and reconstructed scene. Each branch starts from the same saved physics and camera state. One available maneuver is assigned for supervision. Every later free choice is made by the named D1 checkpoint. The receipt includes the first commitment, subsequent model calls, remaining route distance, contacts, signal violations and closest observed clearance. These assigned starts are training experiments and cannot qualify as an unassisted commute.

```sh
PYTHONPATH=. python training/d1/native_lane_returns.py "$CLIPS" "$LANE_CORPUS" "$NATIVE_RESULTS" "$REFERENCE_CHECKPOINT" --url "$LOCAL_SIMULATOR" --sections 4 --seconds 30
```

### Native continuation returns

A first lane choice can look good with the offline driving controller and lose ground when D1 makes the next decisions. The mixed fit uses two measured outcomes for each camera exposure. The physical controller runs for 65 seconds. The native comparison uses a different set of exposures and runs D1 for 60 seconds after its first assigned maneuver. Each pair starts with matching pixels, instruments and traffic. The dataset retains the actual new image and menu whenever the source camera replay differs. Unmatched forks contribute no label.

Run `python training/d1/native_lane_fit.py PHYSICAL NATIVE OUTPUT REFERENCE` in the training environment. Each continuation type and each training seed within it receive equal weight in the losses. Validation and test retain separate reports for physical and native outcomes. The comparison credits a change only for progress over the maneuver the reference D1 actually selected. An unmeasured action, a new incident or a material loss holds the checkpoint back. This local test does not establish commute time.

### Three-minute traffic outcomes

A 65-second gain can disappear at the next signal or where a passing lane ends. The optional extension runs two 180-second traffic continuations from the same decision. It requires a recorded control prefix, the same odometer reading, and an exact repeat of the original 65-second results for both choices. It repeats the long pair with its execution order reversed. Both speeds remain under the original controller constraints. Each arm records passage times at 25 m intervals, contacts, signal crossings and off-road frames. A red crossing or a failure to stay in the legal lane supplies no successful progress label. The comparison runs on the training side of the simulator. The native policy receives no future observations.

```sh
python training/d1/extend_lane_returns.py CLIPS PHYSICAL_CASES OUTPUT --url "$LOCAL_SIMULATOR"
```

### Anticipating a queue

The optional lane head can estimate the speed of a currently observed leader six to twelve seconds in the future. It reads current camera tracks, other visible traffic in the same lane, the front-gap history, vehicle instruments and the mapped stop-line distance. The estimate can change D1's relative preference between available lanes. It cannot authorize a lane change, enlarge a measured gap or change the controller's speed limit. A lane without an observed leader has unknown flow.

For offline training only, the labeler matches a reconstructed leader to a uniquely separated, similarly aligned vehicle in the archived traffic reference. Seven reference samples, spaced two seconds apart, must show the same vehicle. If it disappears, that outcome is censored. Vehicle identities, world coordinates and future positions are excluded from the input. This procedure underrepresents cars that leave the field of view quickly.

The local fit trained on seed 8421, selected on 17389, and evaluated once on 29443. On 125 retained passing-lane observations from 45 nonoverlapping time blocks, its mean absolute speed error was 2.35 m/s. The current-speed estimate had an error of 2.78 m/s. Among 58 moving leaders, the corresponding errors were 3.13 and 4.06 m/s. Seven of 31 developing queues were anticipated, with nine positive predictions. These observations come from one test seed. This measures a perception improvement. The optional decision checkpoint still needs a measured lane-choice benefit and a native drive.

```sh
python training/d1/lane_flow_dataset.py ARCHIVE FLOW_DATA
python training/d1/fit_lane_flow.py FLOW_DATA FLOW_MODEL
python training/d1/fit_lane_decisions.py PHYSICAL_CASES OUTPUT REFERENCE --forecast FLOW_MODEL/forecast.json
```

The selective lane checkpoint estimates failed completion for *both* alternatives. A failed or unobserved shift does not establish that staying is safe. Each member omits a different training seed, predicts the shift-minus-keep distance from the native D1 answer activation and the same camera/vehicle inputs, and certifies the receiving action separately. A new choice requires unanimous agreement on direction, minimum gain and completion risk. Otherwise the reference probabilities are returned unchanged. The head never changes a stop, recovery or yielding decision.

After extracting the independent physical lane corpus, run `fit_selective_lane.py CORPUS FEATURES FLOW_JSON REFERENCE OUTPUT`. The report distinguishes an independent improvement from a neutral result that is eligible for a prospective native comparison. Neither is a measured commute improvement.

An offline experiment evaluates lifting off the accelerator for three seconds behind a moving leader whose expected speed is falling. The unchanged reference controller keeps steering and all braking authority in both branches for 180 seconds. It restores the entire traffic scene between branches and repeats the measurement in reverse order. The independent collector samples camera decisions on registered traffic seeds and fixed route sections, including single-lane roads. Its receipt separates a shorter time to common road positions from greater final distance. The two can disagree. These measurements do not enable accelerator lifting in the scored driver.
