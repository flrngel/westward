# Measuring lane choices in the recorded camera scene

The offline recorder can run two lane trials directly in the browser that produced a camera exposure. This is useful when an archived command prefix reproduces the ego instruments but another vehicle has a different position. Such a prefix cannot identify the correct counterfactual outcome by itself.

Start the operator recorder with `trainingLaneTrials: true`. Capture the camera sheets and instruments first. Then call `compareLane(side, approximateStation)` on that recorder. The station estimate identifies a nearby segment of the pre-trip route. One trial keeps the lane and the other enters the indicated adjacent lane. Both run the same responding controller for up to 65 simulated seconds, including a checked return if a lane ends. The result contains progress, contact, red-crossing, off-road and completion measurements. An invalid maneuver has no verified return estimate.

Both branches begin at the same physical instant. The operator restores the traffic and vehicle after each branch, including after an exception. The caller can verify the full traffic and instrument receipts before and after the comparison. The default recorder omits this API. It adds no observations or commands to D1 and never supplies a scored drive.

A trial may trigger a normal navigation replan. The recorder restores the original route and route choices by reference and verifies remaining distance and time. Pass a third argument of `true` to `compareLane` to run the shift first when checking ordering.

For a camera-in-the-loop comparison, call `saveTrainingView()` before taking the exposure. The returned handle can restore the same scene more than once. Each restore includes the unread instrument samples, wheel/IMU differentiation state and stop-bar crossing monitor. Release the handle after restoring the original scene. The caller must separately preserve the driver's perception and decision state. Check the actual camera bytes and complete instrument arrays before accepting paired labels.
