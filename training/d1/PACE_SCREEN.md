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
