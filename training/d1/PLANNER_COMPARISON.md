# Comparing post-trained decisions on the completed commute planner

This experiment holds the maneuver planner at the revision that completed the unassisted 14.43 km drive in 2,317.23 simulated seconds. The camera brake-light estimator and the newly trained D1 decision weights remain active. All signal, obstacle, pavement, following and body-sweep checks from that drive remain in force.

The restored planner is byte-identical to `996b8c7:drivers/local_vision/trajectory_planner.py`. Experimental moving-traffic speed proposals and passing-time predictions are available in the preceding revision. They can change arrival times at upstream queues, even with the same deterministic traffic seed. Reusing an identical trained checkpoint in both planners separates that effect from the post-training update.

Each comparison begins at frame zero. It uses the same traffic, static route, eight camera views, original physics rate and control cadence. Archive agreement or short runs cannot establish a faster full commute.
