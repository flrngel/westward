# Measuring forward clearance from the windshields

The local visual encoder projects the observed lane into the main, wide and narrow windshield images. It samples vehicle-height and road-height pixels at nine distances from the bumper. A shared convolutional encoder and an ordinal distance readout predict where the first occupied part of the lane begins. The model receives the camera strips, onboard pitch and the lateral shape of the reconstructed lane. It receives no simulator pose, route station, clock or actor identities.

The training labels come from oriented footprint intersections in independent recorded episodes. The measured range ends at 34 m. A clear last interval gives no evidence about anything beyond the measurement horizon. The three candidate strips in an exposure share traffic and are correlated. Row counts are not independent trials. Seed 8421 supplied 13,287 training strips. Seed 17389 supplied model selection and seed 29443 supplied an independent diagnostic. On the latter, nearest-bin absolute distance error averaged 2.98 m. The unguarded network also made high-confidence errors on nearby vehicles and people.

The integration is deliberately narrow. A high-confidence open strip can add up to 3 m to a weak, unassociated forward range on a clear road segment. A directly tracked lead, brake lights, an affected crossing, a nearby vulnerable road user, a standing queue or a lane change vetoes the extension. The raw measurement remains in the model packet. D1 chooses its maneuver. The normal swept-body, stopping, steering and pedal checks still apply.

Within the archived weak-range selection, the 0.02 cumulative occupancy threshold proposed 142 extensions on seed 17389 and 168 on seed 29443. None newly exceeded the physical reference range by more than 0.6 m. These sampled cases do not establish road safety or a full-route speed gain.

The reproducible local recipe uses the simulator's model environment.

```sh
python training/d1/collect_lane_depth.py "$CORPUS" "$RUN/depth"
python training/d1/fit_lane_depth.py "$RUN/depth" "$RUN/weights"
```

The committed weights are separate from the D1 maneuver head. The training-time evaluator is never imported by the runtime driver.

The optional depth extension was removed from the default planner after the full fixed-seed drive stalled at a lane taper at 3,315.4 m and 1,009 simulated seconds. The calibration and fitting code remain available for offline study. The original measured camera range again governs the standard driver.
