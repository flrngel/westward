# Low-speed choices beside traffic

The V5 experiment extends the V3 examples used to train Halo V4. It adds examples only when the native menu contains yield and proceed. No other menu, camera processing, control limit or planner choice changes. The D1 backbone remains frozen.

- A correction needs two clean three-second branches from identical starting conditions. The intervention changes the first action. D1 controls both continuations. We keep the actual warmed input, which can have different camera track identities from the archived drive. Its original choice, query and available paths must still agree. A release must gain at least 0.5 m with at least 3 m of forward clearance and 0.75 m of person clearance.
- Retention examples keep an executed choice with a clean continuation. Low-speed releases require adjacent traffic, visible pavement, no relevant crossing or stop, at least 7 m of progress and space ahead for the next three seconds. Holds require evidence of a close obstacle or person. These are conservative imitation labels. They do not establish which action was optimal.
- Camera pixels, reconstruction, instruments, navigation and feasible actions are available at inference. Traffic geometry and future outcomes are used only for offline review. No evaluator or episode data goes into the D1 prompt or fitted representation.
- The validation roads and the 35 m buffer come from V3. Training uses seeds 8421 and 17389. Seed 29443 is a previously inspected diagnostic. Seed 61583 is reserved for driving comparisons. Neither contributes gradients. Consecutive views of the same encounter are not independent examples.

The scope is a simulated commute. Short continuations cannot establish full-trip completion or real-world safety. The existing V3 dataset card describes the unchanged prefix of each split.
