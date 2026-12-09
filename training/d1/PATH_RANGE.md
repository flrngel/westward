# Windshield range on a curved lane

A detection close to the optical axis can belong to a different lane on a bend. A camera reconstruction can also miss the leading edge of a vehicle. The range model uses the windshield boxes, measured lane curvature, projected corners of tracked vehicles, uncertainty in the pavement and the vehicle's inertial measurements. Its fitted lower estimate is a limited supplement to the measured gap. The original gap remains in the model packet, the actor sweeps and the independent braking check. A speed increase cannot exceed the stopping speed for a stationary vehicle at that original range.

The target is measured offline along the pre-trip route, using independent archived traffic observations. Training uses seed 8421, calibration uses 17389 and the held-out seed is 29443. The first unrestricted fit overestimated clearance and was discarded. The deployed candidate also checks a wider corridor around the travel lane, box registration and recent braking. D1 can select the ordinary following or yield actions instead.

Of the 1,153 held-out measurements, 124 warranted testing an increased range. Three still exceeded actual clearance by over 0.8 m, with a maximum overshoot of 10.81 m. This is why the original range retains braking authority. The stationary-target speed limit reduced the physical evaluation to 60 held-out profiles. Each was compared to its original speed request using identical recorded steering and two seconds of genuine traffic dynamics. Median distance gained was 1.14 m. Neither arm made contact, left the road or crossed on red. On the training seed one tight passage left 0.58 m of longitudinal or lateral body separation. These overlapping short trials do not establish full-route speed or general safety. [Detailed results](../../docs/results/d1-original-harness/path-range.json).

Use the corpus and archived source described in [the forward pacing experiment](FORWARD_PACE.md). Run from the repository root.

```sh
mkdir -p "$RUN/maps" "$RUN/range" "$RUN/speed-physics"
for seed in 8421 17389 29443; do
  node training/d1/physical_lanes/export_paths.mjs "$RUN/archive" "$CORPUS" "$RUN/maps" "$seed"
done
PYTHONPATH=.:training/d1 python training/d1/path_range_dataset.py "$CORPUS" "$RUN/traffic" "$RUN/maps" "$RUN/range"
PYTHONPATH=. python training/d1/fit_path_range.py "$RUN/range"
for seed in 8421 17389 29443; do
  node training/d1/physical_lanes/replay.mjs "$RUN/archive" "$CORPUS" "$RUN/speed-physics" "$seed" training/d1/physical_lanes/speed_exposures.json
done
```
