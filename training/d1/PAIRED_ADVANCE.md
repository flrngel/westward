# Learning when a short advance helps

The training unit is a real native D1 choice between holding and an available forward maneuver. Each source includes the full camera montage and reconstruction, the original question, recent context and vehicle instruments. The two branches start with identical physics, nearby traffic and controls. The detached evaluator records what each actually does.

One branch brakes. The other follows the original camera path and target for 1.2 seconds and then brakes. Both run for 4.4 seconds with 5 Hz pedals and 60 Hz physics. Any approach to a stop line remains speed-limited. A positive label requires a stopped, incident-free outcome, at least 0.9 m additional distance, more than 0.95 m physical clearance and more than 2.2 m clearance to cyclists and pedestrians. A forward-induced contact, off-road event, red crossing or depleted clearance can supply a hold label. Ambiguous outcomes are discarded. This evaluates a short commitment followed by braking. It does not establish the safety of following a moving road user indefinitely.

| Traffic seed | Matched experiments | Labeled decisions |
| --- | ---: | ---: |
| 8421 for fitting | 246 | 183 |
| 17389 for selection | 304 | 212 |
| 29443 for independent evaluation | 292 | 213 |

Almost all newly demonstrated decisions advance. Only one new fitting label is a hold. The update also preserves the existing low-speed restart specialist and uses the preceding model's labeled training decisions to limit changes. Validation and test reject an increase in unsafe releases or losses on previously correct benchmark decisions. These checks leave uncertainty in rare hazards. The scored route uses a separate seed. A complete, unassisted real-time simulation remains the final measure of trip duration.

The fitter captures D1's image-conditioned answer representation locally, fits a regularized residual on top of the previous D1 decision head, reloads each candidate and evaluates it. The policy receives no reference actors, fork results, traffic seed or future signals.

```sh
python training/d1/select_brake_advance.py "$CORPUS" "$RUN/paired"
for seed in 8421 17389 29443; do
  node training/d1/physical_lanes/replay.mjs "$RUN/archive" "$CORPUS" "$RUN/paired/physical" "$seed" "$RUN/paired/jobs.json"
done
python training/d1/label_brake_advance.py "$RUN/paired"
PYTHONPATH=. python training/d1/pack_brake_advance.py "$CORPUS" "$RUN/paired"
PYTHONPATH=. python training/d1/fit_brake_advance.py "$CORPUS" "$RUN/paired" "$PREVIOUS_CHECKPOINT" "$V6_FEATURES" "$WESTWARD_RECIPE"
```

The historical archive setup is in [the pace dataset instructions](FORWARD_PACE.md). The packed images must match the archived model-view SHA-256 before D1 is called. Native inference runs with the existing local memory cap.

## Longer commitments and the preceding decision set

A second selection includes real encounters with a person, traffic near the ego path or a governing red light. This uses evaluator information only to sample challenging cases. It runs both branches with 2.2 seconds of commanded motion and 3.2 seconds of terminal braking. A longer unsafe advance supersedes the short label for the same exposure. The model still sees only its original camera image, reconstruction, navigation and vehicle state.

The previous fit corrected 25 additional independent short decisions but lost one previously correct reference decision. The revised fit gives each of the 121 original training decisions its own visual prototype alongside the 183 new training labels. On the 213 independent paired decisions it improved correctness from 163 to 186. Both models advanced in the two cases labeled hold. Previously correct reference test decisions remained correct. These counts describe recorded preference tests, not a full commute.

To reproduce, select the second corpus with `select_brake_advance.py "$CORPUS" "$RUN/longer" --challenging`, replay its jobs and label them using the same commands as above. Then run the following with both label folders. The existing native answer features can be reused when their ordered prompt and image hashes match.

```sh
PYTHONPATH=. python training/d1/fit_paired_anchors.py "$CORPUS" "$RUN/paired" "$RUN/longer" "$PREVIOUS_CHECKPOINT" "$V6_FEATURES" "$WESTWARD_RECIPE" "$RUN/anchored"
```

## Fitting both commitment lengths

The mixed-horizon experiment includes every labeled example from the longer trial, as well as the shorter examples and original training decisions. It checks the pixels, question, options and onboard state before merging duplicate exposures. A failed forward trial at either duration supplies a hold label for that exposure. The optimizer sees each unique physical exposure once. The two validation reports separately measure short advances and the more difficult encounters. The model used as the reference must already have completed its own offline selection.

```sh
PYTHONPATH=. python training/d1/fit_mixed_horizons.py "$CORPUS" "$RUN/paired" "$RUN/longer" "$ANCHORED_CHECKPOINT" "$V6_FEATURES" "$WESTWARD_RECIPE" "$RUN/mixed"
```

A saved candidate is eligible for a short native drive only if its independent report passes. A complete commute from departure measures any change in travel time.
