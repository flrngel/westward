# Predicting the car's motion during a merge

The target lane is a steering reference. The car still needs time to turn its rack and develop tyre forces. The planner now projects the ego body from its current rack angle, yaw rate and lateral velocity through the merge and its braking reserve. Every actor, pedestrian, rear approach and lane-boundary check remains in force. When a merge into the continuing lane is blocked at cruise speed, D1 can consider a checked approach behind the vehicle ahead. The through lane is visible to the planner up to 20 seconds of posted-speed travel before a taper.

The local fit uses the wheel encoder, steering rack and gravity-compensated IMU. It identifies the front and rear cornering response, yaw response, friction and transition from low-speed rolling to tyre slip. It receives no world pose, actor state, signal phase, route station or evaluation drive. The separate maneuver head continues to choose among feasible maneuvers.

```sh
python training/d1/fit_merge_dynamics.py "$CORPUS" "$RUN/merge-dynamics.json"
```

On 1,860 three-second windows from independent traffic seed 29443, the mean endpoint error fell from 4.69 cm with the geometric bicycle to 0.50 cm. The 95th percentile fell from 20.95 cm to 1.27 cm. This measurement supplies recorded future rack and speed to both predictors to isolate vehicle response. A closed-loop drive measures the additional errors from predicted steering, speed and surrounding traffic.

The full benchmark stopped at 335.2 m after returning to its ending lane. The simulator replay measured the tyre response accurately, but that improvement did not establish a better maneuver planner. The default planner therefore retains its previous completed-commute merge behavior.
