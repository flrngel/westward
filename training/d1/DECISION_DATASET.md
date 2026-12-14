# D1 driving decisions

Each row trains the native D1 maneuver head to pick one of the actions available at a real decision. The inputs are the original camera montage with its camera-derived reconstruction, the vehicle instruments and recent intent history in `state`, and the original multiple-choice `query`. `label` is the training target. The original model response is retained as `teacher` for comparison. The label can disagree with it.

Open `train/rows.jsonl`, `validation/rows.jsonl` or `test/rows.jsonl` and resolve each PNG relative to that split. Pass only the image, state and query into D1. Each split has its own traffic seed on the same Portland–Nike route. The split tests transfer to different traffic on familiar streets. The dataset does not measure generalization to another city.

| Label source | How the target was selected |
| --- | --- |
| Paired outcome | The same initial camera, instruments, action history and feasible choices led to two actual three-second continuations. Both avoided contacts and red crossings. Creep gained at least half a metre over yielding. |
| Traffic rule | Camera evidence and offline traffic support an everyday action such as holding behind a blocker, approaching a red signal, slowing behind traffic or starting on clear pavement. Open-road releases require three seconds of clear recorded traffic. These are heuristic targets. An unexecuted alternative has no measured outcome unless it has a paired experiment. |
| Successful execution | The original choice fits the observed context, lasted at least 0.6 seconds, and the next three seconds showed forward progress without an incident. The original distribution contributes 25% of the training target for these examples. |

The five target actions are proceed, approach a stop, slow for traffic, yield and creep. Training rows carry a mean-one loss weight. Rarer scenarios get inverse square-root frequency weighting capped at four before normalization, and corrections get twice their scenario weight. Validation and test rows have unit weight.

Sampling retains corrections and rarely repeats the same behavior at the same location. Consecutive examples of one scenario in an episode are separated by at least three seconds. `manifest.json` lists the counts, action balance, seed assignments and disagreements. The matching line in `evidence.jsonl` records how each label was derived. Physical actor and signal state and future outcomes are offline evidence.

Dedicated crosswalk and junction maneuver classes were too sparse to train separately. Ambiguous signal releases, forced single-action holds, reverse escapes, unusual collisions and unobserved STOP signs are out of scope for this edition. An omitted case supplies no negative label. A held-out label-agreement score measures the labeling policy. Closed-loop driving is needed to measure the effect of a future fit.
