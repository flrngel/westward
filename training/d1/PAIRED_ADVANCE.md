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
