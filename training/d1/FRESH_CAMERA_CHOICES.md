# Fresh camera choices and physical labels

This collector samples ordinary traffic at different approaches to mapped intersections. The eight camera views, vehicle bus, camera reconstruction, action menu and model image follow the same path as a local D1 drive. The sampling policy explores the feasible paths. Its actions are explicitly labeled as exploration and are never treated as expert targets or counted as D1 driving.

The collector stores a raw camera sheet and the exact lossless image for each retained query. A separate operator file contains actor geometry to verify the replay. It never enters the driver request. The dataset can be built on the CPU with one browser and no native D1 model loaded. The Python worker checks the memory use of its process tree periodically. D1 feature extraction and closed-loop reporting use the normal local native runner.

In a separate process, replay all 60 Hz instrument samples, applied commands, odometers, frames and sampled nearby actors. Fork the physical world at each verified exposure. Run a brake branch and the actually offered forward path for 1.2 seconds, then repeat at 2.2 seconds. Each branch ends with 3.2 seconds of braking. Restore and verify the starting traffic and ego state between branches. A disagreement aborts the episode.

Seeds 11003, 13901, 18211 and 22307 are for fitting. Seeds 26513 and 30703 are for selection. Seeds 35419 and 39047 are for model comparison after selection. Keep the scored commute seed out of all three sets. Camera samples close in space or time are correlated.

With Vite serving this checkout on loopback, run from the project root in the local recorder environment.

```sh
export PYTHONPATH="$PWD:$PWD/training/d1" HF_HUB_OFFLINE=1
python training/d1/collect_fresh_choices.py "$RUN/fresh" --url "$SIMULATOR_URL"
node training/d1/physical_lanes/replay_fresh.mjs "$RUN/fresh"
```

Only episodes with both a collection receipt and a complete, verified paired replay are suitable for training. Comparing the model's choices still requires a native D1 run, separate from the collector.

### Short commitments on the original road prompt

To compare an updated policy to the completed road-only D1 model, keep the same camera montage, candidate menu and prompt used by that model. `commute_preferences.py` combines the independently explored clips with measured choices from earlier model drives. It verifies the pixels, strips only the recognized rear-lamp extension, checks duplicate input records and keeps entire traffic seeds apart. Mount the two source image directories at `MEDIA/fresh` and `MEDIA/archive`.

```sh
python training/d1/commute_preferences.py FRESH_TARGETS ARCHIVED_TRIALS MEDIA DATASET INPUT_BANK_1 INPUT_BANK_2
python training/d1/fit_commute_preferences.py MEDIA DATASET ORIGINAL_HEAD ANCHOR_FEATURES WESTWARD OUTPUT
```

The second command captures D1's native visual answer representation and fits a residual on the original maneuver head. The two sources are graded separately. Model selection checks safety releases, net progress over the shared 24-second continuation, and previously correct anchor decisions. Unsafe advances earn zero distance credit. The independent set is opened for final scoring only after selecting weights. A passing receipt permits a physical driving trial. It does not establish a commute time.

## Camera-in-the-loop commitments

`collect_commitment_returns.py` captures two physical continuations of the same camera exposure. Each committed maneuver lasts until the actual intent scheduler requests another decision. Both arms then use the same camera policy for the rest of ten simulated seconds. This continuation is a data collection policy. Only the independent driving evaluations use native D1 throughout the trip. A difference in the restored camera pixels or physical state disqualifies the pair. A retained example binds its camera exposure, D1 montage, prompt and measured trajectories.

Run `commitment_targets.py CORPUS TARGETS` before `fit_commitment_returns.py`. The fit balances traffic seeds and treats the detached labels as a separate auxiliary source. Validation selects among residual weights. The independent check requires more incident-free progress on the new camera-loop evidence, preserves previous safety checks across both detached sources, and rejects losses on protected anchor decisions. One safe full commute is a separate measurement.

The optional `--curriculum left-turns` uses the normal navigation turn list and a separate set of traffic seeds. It samples live model-choice points within 32 m of a left turn and excludes red and amber approaches. Each retained label still comes from two camera-in-the-loop trajectories starting from identical pixels. Longer offline trials with different waiting periods may identify useful intersections to sample. Their outcomes cannot label a single model decision because its actual duration is determined by the camera scheduler.

Supply `--native-checkpoint PATH` to let D1 drive the source episode and both continuations. The operator assigns the first offered maneuver in each branch. Every later model request uses the same local D1 weights, the fresh camera montage and that branch’s own instrument and intent history. The natural first arm must exactly reproduce the original pedal and steering command. Both branches share read-only weights and do inference sequentially. The receipts bind the checkpoint digest and count native calls after the assigned action. These intervention episodes are training measurements. They never serve as an unassisted trip result.

For continuous detached traffic supervision, collect_continuous_traffic.py replays every original control in the original browser, checks all wheel and IMU readings, surrounding traffic anchors, odometer and route distance, and records every compared actor's pose separately from the camera inputs. A standalone Node simulation diverged in its surrounding traffic at frame 86100 on independent seed 8421 despite earlier matching wheels. The original browser reproduced the complete 8970-tick source and its traffic anchors. When a replay does diverge, its receipt limits downstream labels to the last independently matched traffic anchor.
