# D1 decision forks on the Portland–Nike route

This is a local, simulator-only dataset for the native maneuver choice in Liquid D1. The target is a better choice at real disagreements while preserving justified waits. The camera mosaic, reconstructed road, instruments, navigation and decision history come from the temporal driving harness.

## How to use the data

Each split contains rows.jsonl, images/ and evidence.jsonl. Pass only the PNG, state and query to D1. The targetDistribution field specifies the loss target in native action names. The original prediction and probability distribution are retained for audit. The reviewed outcomes, traffic geometry, seed and future events are evaluator evidence. The simulator never supplies these fields to the model. The local MLX and Halo trainers read the same distribution.

For a measured correction, 80% of the original probability of the losing action moves to the preferred action. Probabilities of untested alternatives stay fixed. This keeps a comparison of approaching the waiting line versus yielding from suppressing a third option such as creeping. On a successful decision retained for safety, the target is a mixture of 60% observed action and 40% base distribution. These mixing coefficients are design choices.

The export starts with equal total weight for corrections and retained decisions. It then uses only the training rows to measure conflicts between their loss gradients at the frozen D1 final normalization layer. Weights average one and stay within 0.15 to 3. First, a linear program maximizes the smallest local loss decrease across training cases, measured relative to each case’s own contribution to the summed gradient. A second optimization retains half this achievable margin while minimizing the squared change from the starting weights. The exported sampleWeight is the result. Validation and test rows have unit weights.

## Evidence

* Full-history restarts use earlier exact-state interventions with three seconds of subsequent driving. Each covered at least 0.5 m more than waiting and avoided recorded incidents.
* New interventions replay the prefix in the simulator. The camera tracker warms from the last three seconds, plus approach signal history and accumulated wheel motion. It assigns fresh track identities. The archived and reconstructed versions must agree on the question, feasible path values and base maneuver. Their full reconstruction pixels and tracking history can differ. Both new arms use identical warmed state, input PNG, model response, traffic and instruments. Their first maneuver differs, then normal closed-loop D1 control resumes. Each trial has 15 controls and 180 physics ticks. The comparison lasts three seconds.
* A forward correction needs at least 0.5 m additional route progress and 3 m of remaining forward corridor clearance at sampled control endpoints. An approach ends at a waiting position. It does not grant entry into an occupied intersection. For close-pass trials the evaluator also measures oriented body gaps at each physics tick. A yield correction needs at least 0.15 m more minimum separation when the original pass came within 0.6 m. These are simulator selection thresholds.
* Retention examples capture red braking and green release at the same physical stop line, red waits, road-user conflicts, reaching the waiting position and closing on traffic. A brief yield to a passing bicycle needs both camera evidence and an evaluator track going from alongside to at least six metres ahead. The car must slow to 0.25 mph or less within 0.6 seconds and still advance at least a metre over three seconds. Retained choices have incident-free continuations. They provide no ranking of unexecuted alternatives. Repeated views of the same stop are capped by location and traffic seed. Clear cruising and single-action guards are excluded.

## Split and interpretation

The training and geographic validation partitions use development seeds 8421 and 17389. The validation stretches are listed in manifest.json with a 35 m exclusion zone for nearby training onsets. All seed 29443 examples belong to the test partition. Its route overlaps training. Only training examples enter the weight solver. All three partitions were inspected during data design and selection, including the comparison of two weighting methods. Treat them as development evidence. Use new seeds to establish a full-drive result.

The frozen diagnostic in check_focus.py compares the proposed loss gradient with the desired decisions on each split using the last D1 normalization layer. A positive slope means the proposed direction locally increases the probability of that target. The report includes the initial equal-group weighting and the exported weighting on identical rows. This is a first-order diagnostic. Minibatch AdamW, full-weight training and the quantized deployment can produce different results. Very small case counts make a large apparent percentage change possible from a single event.

## Release review

The reviewed V1 training split changed three of 547 predictions, all restarts. V2 trains on seven measured corrections (four restarts, two approaches to a junction and one yield for rider clearance) plus 27 retained decisions. The 38 evaluation examples include five measured corrections. No evaluation split contains a measured rider-clearance correction.

The table counts positive target log-probability slopes on exactly the same 72 images. The correction-priority experiment reserved half the additional attainable common improvement for the seven corrections after satisfying the common floor. It reduced support for a traffic slowdown and a yield on seed 29443. The common floor was retained.

| Weighting | Training corrections | Training retention | Evaluation corrections | Evaluation retention |
| --- | ---: | ---: | ---: | ---: |
| Equal group weights | 6/7 | 13/27 | 5/5 | 19/33 |
| Common floor, released | 7/7 | 27/27 | 4/5 | 33/33 |
| Extra priority for corrections | 7/7 | 27/27 | 4/5 | 31/33 |

The remaining disagreement is the 9,611 m restart on seed 17389, frame 4200. The reconstruction reports a crossing car. A short crawl advanced 7.22 m versus 0 m for the original decision in a matched three-second trial. The slope for that crawl is slightly negative. It remains in validation. Several positive slopes are also close to zero. The report counts directions, not changes in the winning action.

No observed governing STOP-sign approach is available on this route. A signal estimated as unknown while the guard permits only yielding cannot teach D1 to release. A fallen rider may justify continued waiting. Those cases belong in the perception and path-availability evaluation. The original three primary drives all stalled. This dataset contains local comparisons and supplies no new uninterrupted arrival result.

The choice to collect mistakes encountered by the running driver and evaluate progress subject to safety follows the experimental motivation of [ChauffeurNet](https://arxiv.org/abs/1812.03079) and the [NAVSIM evaluation metrics](https://github.com/autonomousvision/navsim/blob/main/docs/metrics.md). The thresholds, local traffic trials and distributions above are specific to this project.
