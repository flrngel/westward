# Learning when to change a D1 decision

A short preference head can improve progress and still select an unsafe advance on a previously unseen encounter. This experiment trains a second part of the D1 head to estimate the outcomes of advancing at a binary decision. It sees the native visual answer-slot activation, current camera reconstruction, wheel and IMU readings, the offered path and the reference D1 probability. It receives no traffic seed, simulator state, future signal, route station or absolute time. The checkpoint can change only a decision where the reference and the short preference head disagree.

The local training set contains 520 action pairs on five traffic seeds. A group of 96 shallow trees predicts three quantities together: whether advancing breached the measured safety criteria, credited progress over the braking alternative in meters, and which action the physical trials favored. An unmeasured continuation earns no progress credit. Unsafe advances earn no credit even if they traveled farther. Each seed has equal total training weight. The model estimates describe this dataset and have no real-world safety interpretation.

The fit selects thresholds on validation traffic. A changed decision must introduce no new hazardous advances or lost reference anchors there and in the independent check. Search settings and both cohorts are written to the result. The loader verifies the exact parent residual, and the trainer compares the portable forest and the reloaded choices against the fitted estimator. Ordinary D1 checkpoints do not load an outcome forest.

```sh
python training/d1/fit_commitment_outcomes.py "$MEDIA" "$DATASET" "$ANCHORS" "$WESTWARD" "$REFERENCE" "$SHORT_HEAD" "$OUT"
```

The focused driving check starts on a separate seed. The reference drives while both heads read the same native answer slot. At their first disagreement it restores the identical car, traffic, camera and instrument state and gives each native checkpoint 72 seconds to drive independently. It saves the applied commands, camera hashes and outcomes for both branches. Searching stops at the first disagreement, including an unfavorable one. Failure to find a difference or any incident on the candidate branch cannot count as an improvement. Search origins, duration and seed must be registered before driving. Only an uninterrupted full-route evaluation can establish the commute time.
