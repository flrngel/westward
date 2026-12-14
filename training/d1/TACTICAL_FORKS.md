# Learning from a pair of driven maneuvers

The tactical set extends the V6 decision set. Each comparison starts with a fresh, independent traffic episode. Native D1 drives the prefix. At an actual model decision, the recorder drives its preferred action and one other feasible action. D1 controls the remaining decisions in both continuations. Following comparisons last seven simulated seconds and lane comparisons last twelve.

Both first decisions use the same archived eight-camera exposure, instruments, reconstruction, prompt and native probabilities. The second branch replays the accepted physics commands to the original frame. The collector checks nearby traffic, instruments and remaining distance. It records any difference between the first camera exposure and the freshly rendered replay, which can have different wheel animation. Every subsequent exposure comes from the active branch.

The label builder checks contact, off-road travel, red crossings and physical clearance before comparing route progress. When both outcomes are safe it requires at least two metres or six percent of progress difference, whichever is larger. Other choices keep their original probability mass when correcting D1. Simulator geometry and outcome comparisons are label evidence and never enter a policy input.

Use the existing frozen model environment and a local simulator server. Set `CORPUS` to the independent multi-seed recordings, `V6` to the V6 dataset, and `RUN` to a fresh experiment directory.

```sh
python training/d1/tactical_forks.py http://127.0.0.1:5173 "$CORPUS" training/d1/recipes/tactical-sections.json "$RUN/forks"
python training/d1/tactical_dataset.py "$V6" "$RUN/forks" "$RUN/dataset"
```

Seeds 8421 and 17389 supply geographically separated training and validation approaches. Seed 29443 supplies the independent test traffic. The fixed 61583 benchmark seed is excluded. A clean comparison does not guarantee a distinct label. An offline classification gain does not demonstrate a faster full commute.
