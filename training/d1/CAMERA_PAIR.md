# Reusing a local camera departure

An independent training comparison can reuse a previously captured parent drive. Supply the actual source commits, checkpoints and recorded movies. Keep each movie next to its receipt, JSONL and input ZIP. Both departures must use the same traffic, camera engine, control cadence and window. The candidate still drives the window in the simulator.

```sh
python training/d1/grade_camera_pair.py \
    --parent "$PARENT/small/candidate.mp4" d6e4b1c "$PARENT/train/checkpoint" \
    --candidate "$RUN/small/candidate.mp4" 0ea2950 "$RUN/train/checkpoint" \
    --min-gain 50 "$RUN/live-pair.json"
```

The grader rejects changes to the simulated world and browser recorder, verifies checkpoint digests and archived exposures, and requires identical instruments and camera hashes up to and including the first different command. The report distinguishes a new vote with identical model inputs from changes to the perception or tracking pipeline. Git references are supplied by the experimenter and checked against the recorded package versions. The audit cannot prove a checkout had no uncommitted edits.

Use the measured route progress over the common interval. A faster departure remains a development result. Only a full run audited by nike_goal.py can qualify for promotion.

## Taper experiment

An optional lane choice could lose its mapped end near a signal when the instantaneous range estimate no longer classified the leader as slow. The new correction uses paired physical arrival costs on eight training seeds. It adjusts the odds between the D1 pass and the highest-ranked legal through action when the leader tag drops. It cannot add a maneuver. The training pairs mask the tag after scoring the older prompt, so the actual changed menu needs a live test.

| Measure | R575 | R580 |
| --- | ---: | ---: |
| Development seed | 367021 | 367021 |
| Simulated seconds | 160 | 160 |
| Time below 1 mph in seconds | 124.0 | 91.6 |
| Remaining route in meters | 14120.237 | 13952.879 |
| D1 calls | 92 | 236 |

Both drives were clean. At frame 1380 the prompt, model view and instruments matched. D1 changed from changing right to slowing in lane. The difference at 160 seconds was 167.36 m in favor of R580. The archived parent accounted for 183.12 seconds of control computation. That figure excludes the time to audit the pair.

R580 checkpoint digest `77665148df0f1bdfb2e633eb78664c75e8f489774fcd03456658f4ce212828f3` failed the actual route test. The same recording resumed from frame 21012 after fixing the replay encoding of NumPy flags. Across 8,133 intervals it reached 9,926.92 m at 1,626.6 s and stopped on a collision. There were 3,402 D1 calls, 364.0 s below 1 mph, no recorded red crossings, people hit or off-road time. The collision counts as a failure.

The original browser replay reproduced the impact at physics frame 97590. A transverse car was 2.679 m above the ego reference point, inside the simulator's 2.8 m vertical collision threshold. The nearby car on the same level was 4.16 m to the right. A separate Node replay disagreed at the impact and was discarded. No collision rule, world geometry, traffic or benchmark limit was changed. The diagnostic was kept separate from fitting.
