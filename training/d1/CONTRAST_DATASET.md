# D1 maneuver supervision, V3

This local release extends the V2 Portland–Nike training split. The validation roads and the separate traffic seed have already informed development. The validation and test files are byte-identical to V2. Fresh closed-loop scenes are needed to measure driving changes.

The model sees the camera mosaic with its reconstructed scene, onboard measurements, navigation and available trajectories. Offline simulator geometry, episode identity, position along the route and future outcomes stay in the evidence files. There is no governing STOP sign in this collection.

The existing comparisons are described in the V2 card. Three additional corrections use the same matched three-second procedure. The two branches share the warmed camera reconstruction, vehicle state and traffic, then change only the first maneuver and return control to D1. The camera tracker has three seconds of warm-up and fresh track identities. The archived decision must match its question, feasible paths and base choice. The additional review also records a rejected intervention.

The extra retention cases cover yielding to a nearby person, departing at walking speed with room ahead, and moving past a nearby road user outside the forward corridor. They require clean continuations. The selection favors uncertain decisions, with a 35 m separation for each training seed and available choice set. The camera and evaluator must both support a close-person hold.

The native D1 backbone stays frozen. A radial basis output layer learns a residual over its calibrated choice logits. Its inputs are the normalized D1 answer-slot embedding, speed, continuous proximity to road users from camera tracks, and crossing visibility. Separate weights cover menus with measured corrections. Other menus use the base readout. Training minimizes regularized soft-target cross entropy with equal row weights. For comparisons, 80% of the losing action's original mass moves to the preferred action. For retained decisions the target mixes 60% observed action with 40% original distribution.

The checkpoint contains numeric centers and learned coefficients for the pinned MLX model. It needs the base model and the project's maneuver head loader. It contains no frame IDs, route positions, ground-truth traffic or action lookup table. This is a local simulator experiment. A short branch is insufficient evidence of an uninterrupted commute.
