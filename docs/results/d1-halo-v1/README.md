# D1 driving post-training on Halo

Full-weight supervised training improved decisions on previously unseen camera scenes. In live driving, the tuned model hit an obstacle earlier on all three paired traffic seeds. Median route progress to first contact fell from 415.9 m to 288.0 m. The regular local driver continues to load the original D1 by default.

## Closed-loop driving on the Mac

Both models ran in MLX 4-bit with the same eight cameras, image-derived perception, vehicle instruments, ordinary navigation, actuator, and visual safety envelopes. Each drove the same Burnside Bridge to Nike route variant with moderate traffic at 60 physics ticks per second and a decision every 12 ticks. The stopping conditions were first contact, 45 simulated seconds without two metres of progress, arrival, or a 120-second horizon. All six runs ended at contact.

| Traffic seed | Base progress | Tuned progress | Base contact | Tuned contact |
|---|---:|---:|---|---|
| 59173 | 415.9 m | 295.9 m | building | building on West Burnside Street |
| 64091 | 415.4 m | 288.0 m | pedestrian | building on West Burnside Street |
| 71633 | 415.9 m | 28.1 m | building | traffic vehicle on Burnside Bridge |

The base selected neutral steering on all 1,180 decisions. The tuned model selected a non-neutral rack on 141 of 419 decisions. The evaluator recorded 1 person hit by the base and 0 by the tuned model over the shorter tuned runs. An evaluator-only replay reproduced all six speed and contact traces and located the impacts. Local inference p50/p95 was 144/182 ms for the base and 122/144 ms for the tuned model. Episode lengths and observed scenes differ, so these latencies describe the actual drives.

## Previously unseen camera scenes

The table uses all 344 held-out observations and the same local model API used by the driving worker. Each prediction contains one maneuver and one steering setting. The direction score counts left or right only for examples requiring a non-neutral correction.

| Local 4-bit measure | Base D1 | Tuned D1 |
|---|---:|---:|
| Maneuver | 59.9% | 97.7% |
| Exact steering target | 34.3% | 72.7% |
| Both choices correct | 19.8% | 70.3% |
| Correct direction when steering was needed | 0.0% | 94.2% |
| Hold or approach on a stop target | 30.4% | 94.6% |
| Proceed or creep on a go target | 97.4% | 100.0% |

The native H100 evaluation separately ran the same scorer for both checkpoints over three matched, seeded resamples of held-out episodes. Mean joint accuracy rose from 18.34% to 72.39%. The physical driving trials above use fresh traffic seeds. [Machine-readable results](metrics.json)

## Data and training

We rendered 1,720 observations across 30 road sites. The train, validation and test sets have 1,032, 344 and 344 rows from 18, six and six sites respectively. There are 444 matched training groups where instruments and navigation are identical while the correct maneuver differs. Collection varies steering errors, heading, STOP visibility, signal phase, and the presence of a stationary lead. The learning inputs contain mounted-camera images and their history, measurements and estimates available on the car, and ordinary navigation. Road geometry, fixture identity and the correct actions stay in the collector or evaluator.

On one H100, Halo's classification trainer optimized the two native D1 choice slots with cross-entropy, updating 1,918,181,888 trainable parameters using AdamW. A one-step test on the fit archive measured a native parameter and decision-score change, then saved and reloaded the model with a maximum score difference of zero on its probe. Full training took 838.1 seconds across two epochs and 516 updates. Validation selected step 516. The Mac export uses the official MLX 4-bit layout with 732 arrays. [Training code and reproducible simulator snapshot](https://github.com/flrngel/halo-private/tree/work/competition/westward)

## Compute and startup alert

Modal reported $2.03 in usage across the experiment at 10:52 a.m. Pacific on December 4. Its crash-loop email referred to the first pilot, which failed while resolving a checkout path on the remote worker. We corrected the path and stopped that pilot at 10:34 a.m. Pacific. The alerted app showed $0.00 in the usage report. All eight experiment apps had zero running containers at the final check.

## Limits

The collection holds steering neutral during the short history leading to each labeled target. It includes static lead-car fixtures and isolated approach scenes. Moving traffic, repeated corrections made by the model, pedestrian/cyclist interactions, and navigation through a complete turn need additional supervision. The live regression establishes the gap between this offline task and driving. It does not isolate the contribution of each missing scenario.

The checkpoint remains an opt-in research artifact. To compare it, start a simulator worker and pass the same manifest to the two commands below. The checkpoint directory is the one produced by the MLX export.

```sh
python -m drivers.local_vision.inkling_worker "$WORKER_MANIFEST" --model d1 --seed 59173 --ticks 7200 --stall-seconds 45 --stop-on-contact
python -m drivers.local_vision.inkling_worker "$WORKER_MANIFEST" --model d1 --d1-dir "$D1_MLX_DIR" --seed 59173 --ticks 7200 --stall-seconds 45 --stop-on-contact
```
