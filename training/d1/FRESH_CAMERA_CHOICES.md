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
