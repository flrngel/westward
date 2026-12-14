# Reproducing the D1 camera input

The recorder uses `opencv-python-headless==4.14.0.94`. MLX-VLM also requests the regular OpenCV distribution. Both wheels install a native extension at the same import path. The script environment excludes the overlapping distribution. Before collecting a camera observation, the harness checks the loaded extension against the headless wheel's installation record. New driving receipts include the loaded version and the extension's SHA-256 digest.

An independent replay used the camera JPEGs and wheel samples from the seed 29443 drive starting at route station 5050 m. With the pinned binary, eleven consecutive exposures reproduced the recorded road-user identities, positions, fitted bodies, camera assignments and image boxes exactly. Separately, at the benchmark origin, the two installed binaries produced 12 versus 13 tracks from identical bytes. The differences appeared before the first vehicle command. Comparisons across the two runtimes confound camera reconstruction with driving policy changes.

Use the embedded script environment for the recorder. For direct Python training, install the same headless wheel and check `drivers.local_vision.camera_runtime.camera_runtime()` before collecting observations. Older receipts do not identify their loaded extension. Do not infer camera parity from a listed package version alone.

The supervisor verifies its child interpreter before launching Chrome. If an older uv environment contains both wheels, it synchronizes the exact environment and reinstalls the headless wheel once. Inspect the loaded binary with `uv run --exact --python 3.12 scripts/nike-commute/record-model.py --camera-runtime`.

[Accelerated camera passes](CAMERA_ACCELERATION.md) use the same source weights and record the alternate runtime in every receipt.
