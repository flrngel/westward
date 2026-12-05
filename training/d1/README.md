# Post-training the native D1 driving policy

Start from simulator commit `3969c70`. Its parent-line driving implementation completed the Burnside Bridge to Nike commute. D1 receives the original 864 × 360 camera mosaic and ego-forward reconstruction, vehicle and route state, and the currently feasible named trajectories. It selects one trajectory. The original controller turns that choice into pedals and steering. If only one path is feasible, D1 answers a separate question about why the car must hold. A change in that explanation alone cannot change vehicle motion.

## Data

Use the original recorder JSONL, its adjacent result JSON, and its matching camera JPEG archive. Use the Python environment from `scripts/nike-commute/record-model.py`.

```sh
python training/d1/build.py drive.jsonl drive.inputs.zip /path/to/new/dataset
```

The builder verifies the camera hash and reconstructs every selected pre-decision image against its archived RGB hash. It copies the exact structured input and ordered choice question. Post-step positions, contact counters and the operator's overhead view are excluded from model inputs. The original recorder uses a mapped route and geolocated road geometry.

The source is one uninterrupted, contact-free commute. The route is split by distance, with a 65 m buffer around validation and test boundaries. Maneuver supervision comes from actions D1 actually took. For hold explanations, an explicit binding vehicle/pedestrian conflict or stopping signal supplies a second source of supervision. Ambiguous cases retain the demonstration. This target measures the explanation of the planner's decision, not the accuracy of the planner's perception in the physical world.

## On the Mac

```sh
python training/d1/local_fit.py /path/to/dataset /path/to/new/run
node scripts/nike-commute/record.mjs /path/to/drive.mp4 --checkpoint /path/to/new/run/mlx4
```

The local fit updates the 2,048 existing weights of the language model's final RMSNorm. It caches the answer-slot activations from real image-conditioned D1 forwards. The vision tower, multimodal representation and tied option embeddings stay frozen. Candidate updates include a projection that preserves narrow maneuver score margins on training examples. Selection uses validation geography, prioritizes grounded hold explanations, and limits loss of maneuver agreement to one percentage point. The exporter writes a self-contained MLX checkpoint. The fit compares native predictions from the in-memory and disk-loaded candidate and evaluates both models on held-out road segments.

## Full-weight fit with Halo

Use the competition Halo checkout and the pinned upstream D1 weights in the private training volume. Archive upload includes only the training split. The GPU job verifies the upstream weights, runs a one-update save/reload check on both question types, then starts one epoch from upstream D1. The full run also checks reloading before writing its receipt. For a different installation, run `fit.py` in the Halo Hopper image against a local copy of the upstream checkpoint.

```sh
HALO_CHECKOUT=/path/to/halo modal run training/d1/modal_fit.py --train /path/to/dataset/train
python training/d1/export_mlx.py /path/to/retrieved/full/checkpoint /path/to/new/mlx4
```

Run `python training/d1/compare.py base.mp4 candidate.mp4 historical.mp4` on matched recordings to compare actual applied controls, distance and contacts. The report also counts exact matches between the historical and freshly recorded baseline inputs and decisions. Higher probability for the demonstration alone does not establish stronger driving.

## Recorded local result

The native MLX checkpoint reloaded with identical probabilities. The candidate matched all 269 held-out maneuver choices. Both models correctly explained 47 of 51 independently labeled holds. Across all 69 hold explanations, agreement with the combined supervision fell from 65 to 63. The two models applied the same 300 controls in the 60-second Burnside departure, traveled 344.36 m and recorded zero contacts. These results support keeping the original D1 as the default. The post-trained checkpoint can be loaded explicitly. [Dataset, weight identity, held-out scores and driving receipts](../../docs/results/d1-original-harness/local-post-training.json)
