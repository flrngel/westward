# Local training pace screen

Use this optional operator check to save work on unlikely candidates. Keep the full episode flag for scored evaluations. The estimator never sends data to the driver. It cannot tell which trips are physically possible.

Build the schedule from the six complete independent instructor recordings and their browser receipts. The builder checks source digests, the common origin, terminal counters and time order. It does not read traffic seed 61583. Each 500 m checkpoint uses the fastest **continuous** remaining trip seen from that point, plus 90 seconds of slack. A vehicle has to miss two checkpoints in a row before the worker stops.

```sh
python training/d1/build_pace_screen.py "$INSTRUCTOR_ARCHIVE" "$RUN/pace.json"
python scripts/nike-commute/record-session.py "$RUN/trial.mp4" --url "$URL" \
  --seed "$SEED" --episode-limit-seconds 1800 --pace-screen "$RUN/pace.json" \
  --worker-python "$PYTHON" --checkpoint "$CHECKPOINT"
```

A screened recording has `screenedOut=true`, `episodeComplete=false` and two missed checkpoints in `paceScreen.missed`. Never include it as a full evaluation. To finish a screened trial, use a new output path, replace the pace flag and its argument with `--resume-from "$RUN/trial.mp4" --complete-episode` and keep the same runtime and checkpoint. A clean final promotion still requires a fresh full run.

The initial 30-second buffer incorrectly culled the only on-time instructor trip when held out. The revised schedule kept both 1797.8 s and 1805.1 s drives when each was left out in turn and rejected the four other drives, all over 1900 s. This is a small calibration set. On three previously completed failures the screen would have stopped at 927.8, 968.6 and 968.6 simulated seconds. These are retrospective savings in control ticks, not measured wall-clock speedups.

## What the completed clocks show

Run `python training/d1/audit_route_times.py "$RUN_ROOT" sections.json` only for retrospective analysis. Inputs are independent of the training screen. Do not use these held-out results as features or labels.

On 35 archived clean, unassisted evaluations of seed 61583, two reached the entrance. The shortest was 2317.23 s. Taking the shortest observed traversal separately for each 2 km section and then the final approach totals 1943.47 s. With 1 km sections the sum is 1777.27 s. These sums combine incompatible trajectories and arrival phases. They do not establish that a particular time is attainable. Only two recordings cover the last 2 km.

The largest 1 km difference is from 9 to 10 km. The fastest completion took about 229 s there. Another drive took 73 s, including 99 fewer seconds below 1 mph. That other drive missed the overall deadline too. A 160 s departure alone does not predict late traffic. The newer D1 signal-margin policy gained 91.72 m in the departure test and still missed Nike with 5147.29 m remaining. No incomplete movie supersedes the previous clean finish.

## Adaptive training screen

Add `--adaptive` to the builder to set the margin independently at each split. Take the difference between the two shortest observed suffix times, round up to whole seconds, add 10 seconds, and cap at 90 seconds. Space checks by at least 27 s so that a sudden drop in uncertainty cannot make deadlines run backwards. Checks at or after the time limit are discarded. The default schedule is unchanged.

Leave-one-traffic-out replays retained the same two near-target trips and rejected the same four slow trips. On eight archived failures (470, 484, 489–492, 494 and 496), the shorter schedule would have avoided 23,605 control ticks and 10,429 model calls compared with the original screen or the actual end, whichever came first. This estimate is retrospective. Two nearby clocks may both be slow, and a novel fast recovery could be missed. Keep this option off for the final evaluation.

## Screening for a possible recovery

Use `--recovery` on the **builder** when the adaptive screen would discard a promising model at the first downtown lights. Supply the resulting JSON to the existing recorder option `--pace-screen`. This runs the same simulation and changes only when the evaluator can end a training attempt. Keep the screen off for a final verification.

For every remaining route, allow one switch between independent instructor recordings. Consider every handoff with at least five recorded intervals on either side. Sum the quickest measured first leg and the quickest measured second leg. Allow ten additional seconds, and retain the original adaptive deadline if it gives more time. A single missed deadline never stops the car. The two legs can come from incompatible traffic phases, so their combined time is an optimistic estimate.

Leaving each of six independent traffic seeds out in turn retained the 1797.8 s and 1805.1 s instructor trips and screened the four trips above 1900 s. The original adaptive deadlines were unchanged. Replay of the operator stream from four audited failures gave the following estimates. These recordings took no part in fitting the deadlines.

| Recording | Recorded duration (s) | First possible stop (s) | Remaining control ticks |
| --- | ---: | ---: | ---: |
| R17 | 2317.23 | 916.8 | 7002 |
| R549 | 1800 | 916.8 | 4416 |
| R580 | 1626.6 | 957.6 | 3345 |
| R593 | 1800 | 640.6 | 5797 |

R17 reached Nike late. Its row counts only whole remaining ticks. These are simulated clocks, not measured wall time savings. No stopped run qualifies as a full evaluation.

## Measure a late arrival separately

To find out whether a timed-out run can still improve the previous finish, give the session recorder a new output, the unchanged checkpoint, `--resume-from` the timed-out movie, `--complete-episode`, and an explicitly larger `--episode-limit-seconds`. This is available for an intact origin departure ending exactly at its time limit. The worker replays and verifies the camera and instrument history, policy revision and applied controls before continuing. The joined movie omits the earlier end card. The new receipt records the earlier deadline and receipt hash. Keep the original timeout and its audit. The 1,800-second target in nike_goal.py stays fixed even when measuring delay after a timeout.
