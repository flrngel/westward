# Measuring lane choices in the recorded camera scene

The offline recorder can run two lane trials directly in the browser that produced a camera exposure. This is useful when an archived command prefix reproduces the ego instruments but another vehicle has a different position. Such a prefix cannot identify the correct counterfactual outcome by itself.

Start the operator recorder with `trainingLaneTrials: true`. Capture the camera sheets and instruments first. Then call `compareLane(side, approximateStation)` on that recorder. The station estimate identifies a nearby segment of the pre-trip route. One trial keeps the lane and the other enters the indicated adjacent lane. Both run the same responding controller for up to 65 simulated seconds, including a checked return if a lane ends. The result contains progress, contact, red-crossing, off-road and completion measurements. An invalid maneuver has no verified return estimate.

Both branches begin at the same physical instant. The operator restores the traffic and vehicle after each branch, including after an exception. The caller can verify the full traffic and instrument receipts before and after the comparison. The default recorder omits this API. It adds no observations or commands to D1 and never supplies a scored drive.

A trial may trigger a normal navigation replan. The recorder restores the original route and route choices by reference and verifies remaining distance and time. Pass a third argument of `true` to `compareLane` to run the shift first when checking ordering.

For a camera-in-the-loop comparison, call `saveTrainingView()` before taking the exposure. The returned handle can restore the same scene more than once. Each restore includes the unread instrument samples, wheel/IMU differentiation state and stop-bar crossing monitor. Release the handle after restoring the original scene. The caller must separately preserve the driver's perception and decision state. Check the actual camera bytes and complete instrument arrays before accepting paired labels.

### Measuring the real commitment

`training/d1/collect_commitment_returns.py OUTPUT --url URL --sites 3 --max-cases 3` collects live two-choice examples on separate fitting, selection and test seeds. The first choice is assigned for the experiment. The planner, cameras, wheel instruments and normal intent scheduler then run at their original rates. As soon as the scheduler requests another action, both arms use the same deterministic camera policy for the remainder of ten seconds. The recorder stores the first commitment duration separately from its downstream return, the actual controls, nearest body clearance, incidents and RGB hashes. Neither arm is a scored D1 drive. Never supply the operator receipts to a live policy.

A detached training tape can behave differently in the camera browser. To generate a replacement continuation, replay its clean prefix with the training recorder, fork the live browser simulation, and compare admissible controls under ordinary vehicle dynamics, signals, roadside geometry and traffic. Branches restore the original physics and traffic before returning to the recorder. The result is a candidate teaching tape. A separate camera-browser replay must certify its actual distance, arrival and incident counts before it supplies examples. This search is available only on a recorder created for training trials. It cannot drive a scored D1 episode.

```sh
PYTHONPATH=. python training/d1/repair_browser_demonstration.py "$TAPE" "$OUT" --seed "$SEED" --seconds "$CLEAN_PREFIX_SECONDS" --limit "$HORIZON_SECONDS" --url "$LOCAL_SIMULATOR"
PYTHONPATH=. python training/d1/capture_demonstration_bus.py "$OUT/$SEED-controls.jsonl" "$OUT/verified" --seed "$SEED" --seconds "$HORIZON_SECONDS" --url "$LOCAL_SIMULATOR"
```
