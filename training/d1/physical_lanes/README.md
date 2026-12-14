# Physical trials for short passing lanes

These offline trials ask how much forward progress a pass actually buys before the lane ends. Both branches start from the same recorded traffic, pedestrian, integrator and random-generator state. Both run the same reference follower using the original 60 Hz physics. One keeps the through lane and the other attempts the adjacent lane. The training controller can inspect simulation geometry. D1 receives none of that geometry during driving.

The 236 exposures come from three independent traffic seeds. A usable pair requires a valid original-lane rollout and an attempted adjacent-lane rollout. A missing rear gap, an early lane end, a failed reconstruction of the original episode, or an unsuccessful steering attempt is not evidence of a successful pass. The results record these cases explicitly. The 13-second teacher trajectories are local evidence. They cannot establish commute time or substitute for an unassisted D1 drive.

At runtime, onboard navigation supplies the remaining lane length and the next signal distance. Windshield and surround reconstruction provide the slower vehicle's range, length and speed. The driver budgets time for changing lanes, getting sufficiently far ahead, returning, and braking. A waiting vehicle in an ending lane may ask D1 to select a walking-speed return upstream of a signal when the merge, whole-car clearance and stopping reserve fit before the line. All receiving-lane visibility, rear-gap, crosswalk and actor-sweep checks remain in force.

Use the archive and corpus described in [the forward pacing experiment](../FORWARD_PACE.md). Run the following from the repository root.

```sh
mkdir -p "$RUN/physical"
for seed in 8421 17389 29443; do
  node training/d1/physical_lanes/replay.mjs "$RUN/archive" "$CORPUS" "$RUN/physical" "$seed" training/d1/physical_lanes/exposures.json
done
python training/d1/physical_lanes/fit_time.py "$RUN/physical" "$RUN/passing-time.json"
PYTHONPATH=.:training/d1 python training/d1/physical_lanes/review.py "$CORPUS" "$RUN/physical" "$RUN/physical" "$RUN/pair-review.json"
```

The timer was fitted on seed 8421 and selected on 17389. The selected 80th-percentile fit takes 2.8 seconds for one completed shift. The fitted width-over-speed term is zero on these observations. The timing model has no traffic seed, position, street or clock input. The independent timing sample contains 36 completed shifts on seed 29443. The [physical pair results](../../../docs/results/d1-original-harness/short-passing-lanes.json) count actual withheld opportunities separately from incomplete trials.
