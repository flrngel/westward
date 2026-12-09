# Seeing brake lights in traffic

A three-class model distinguishes visible lit and unlit rear lamps from other viewpoints. Its inputs are synchronized windshield crops of a tracked vehicle, its estimated body geometry and changes in the observed colors. It samples every 400 ms. The driver only receives a label after two consecutive confident readings agree. Ambiguous or stale measurements are omitted. Lamps alone reveal neither movement nor right-of-way. The model leaves the path and pedal safety checks intact.

Detached supervision uses the rendered simulator's brake threshold, vehicle orientation and traffic identity to identify labeled examples. A replay verifies the original bus measurements, nearby actor poses, speed and odometer before accepting labels. Those values never enter the lamp model. Frames without an unambiguous physical match do not receive a label.

| Sample | Result |
| --- | --- |
| Fitting on seed 8421 | 11,952 vehicle observations |
| Selecting confidence thresholds on seed 17389 | 19,333 observations |
| Independent seed 29443 | 19,970 matched observations |
| Confident unlit rear lamps | 98.1% precision, 65.3% recall |
| Confident lit rear lamps | 98.0% precision, 90.9% recall |

These are single-exposure measurements on overlapping frames. They do not bound errors for every vehicle in traffic. Among 870 sampled ambiguous matches, 52 emitted unlit and 81 emitted lit. Their true states are unknown. The driving-time effect needs a separate closed-loop result. Turn signals and predicted departures failed separate validation and are not reported to D1.

With the verified historical simulator checkout and local camera corpus described in [the pace dataset instructions](FORWARD_PACE.md), reproduce the fit using the local simulator Python environment with scikit-learn installed.

```sh
mkdir -p "$RUN/lamp-reference"
for seed in 8421 17389 29443; do
  node training/d1/replay_lamp_labels.mjs "$RUN/archive" "$CORPUS" "$RUN/lamp-reference" "$seed"
done
PYTHONPATH=. python training/d1/brake_observation_dataset.py "$CORPUS" "$RUN/lamp-reference" "$RUN/lamps"
python training/d1/fit_brake_observation.py "$RUN/lamps"
```
