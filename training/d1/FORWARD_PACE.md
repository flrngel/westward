# Learning when a moving queue leaves braking room

Five consecutive camera reconstructions and wheel/IMU readings describe the gap, its rate of change, the two windshield detections, and the shape and motion of the visible leader. The fitted model evaluates four small increases over the normal following request. D1 receives an additional pacing option only when its lower estimate of braking reserve clears the calibrated threshold. It can still select the ordinary follow speed or yield. Each new trajectory is swept against all reconstructed road users. Pedestrians, active traffic controls, crossing approaches, clipped flanks, close brake lamps, and unconfirmed ranges disable the option. The final pedal controller keeps its independent emergency-braking check.

Offline labels measure what each speed profile would do over the following two simulated seconds against the recorded positions of other road users. They retain a braking reserve, a following gap, and vulnerable-user clearance. These are short physical projections. Other drivers did not actually react to hypothetical actions. Their validity for driving is tested in a fresh closed-loop D1 episode.

The archive replay is isolated from policy inference. It evaluates the original simulator version, verifies every archived wheel/IMU exposure, nearby actor identity and orientation, and each applied-control speed and odometer. A mismatch stops that section. Only its already verified prefix is retained. The fitted policy never receives world coordinates, actor IDs, clock, traffic seed or route station.

From the repository root, with the local simulator Python environment active and scikit-learn installed:

```sh
mkdir -p "$RUN/archive" "$RUN/traffic"
git archive 1c0792e920544b54f5f7fa58d91985b1a6e76b6c src scripts/nike-commute/route-start.js package.json public/data | tar -x -C "$RUN/archive"
ln -s "$PWD/node_modules" "$RUN/archive/node_modules"
for seed in 8421 17389 29443; do
  node training/d1/replay_traffic_labels.mjs "$RUN/archive" "$CORPUS" "$RUN/traffic" "$seed"
done
PYTHONPATH=. python training/d1/forward_pace_dataset.py "$CORPUS" "$RUN/traffic" "$RUN/pace-data"
python training/d1/fit_forward_pace.py "$RUN/pace-data" "$RUN/pace-fit"
```

Selection used seed 8421 for fitting and 17389 for calibration. The selected model offered a faster path in 41 of 777 eligible exposures on independent seed 29443. In 39, it gained more than 12 cm over the short horizon. None of the 41 breached the defined reserve, and the smallest remaining reserve was 1.48 m. Adjacent exposures overlap. These figures do not measure minutes saved over a commute.
