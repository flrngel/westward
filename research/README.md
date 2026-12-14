# Run an earlier driving experiment

The default checkout runs the [R850 reference driver](../docs/r850.md#run-the-reference-driver). Use it for the Nike route, pacing tests and intent audits. The earlier experiments use different controller inputs, decision timing and checkpoint formats. Prepare a separate copy when reproducing one of them.

| Profile | Experiment | Original revision |
| --- | --- | --- |
| `native` | Native D1 road decisions with the original camera and traffic estimates. Use the default `road` recorder input. | [5b27226](https://github.com/flrngel/westward/tree/5b27226ec88b07a5b940a6462dffd8ba4d4afa3e) |
| `recovery` | Brake lamps, queue behavior and recovery after an interrupted pass. | [fad2046](https://github.com/flrngel/westward/tree/fad20460db8f644260b040d09c39c8b6d6c5b13b) |
| `early-lanes` | Earlier lane selection with the recovery recorder. Use `training/d1/paired_lane_deployment.py --deployment` to compare deployed policies. | [eeeb0cb](https://github.com/flrngel/westward/tree/eeeb0cb5b7f472494a2a66064a27dbd25a3728c9) |

From a Git checkout, use Python 3.12 and choose a new output directory outside the repository.

```sh
RUN=$(mktemp -d)
python3 research/prepare.py recovery "$RUN/driver"
cd "$RUN/driver"
npm ci
npm run dev -- --port 5173 --strictPort
```

Run that experiment's Python tools from the prepared directory. The script copies the tracked simulator, driver and training files, then applies the selected profile's overrides. It leaves the checkout and other experiments alone. The prepared copy uses the shared simulator on your current branch. For an exact historical source tree, use the linked revision.

The [training notes](../training/d1/README.md) describe the original experiments. Some require unpublished intermediate checkpoints or camera recordings. Use a matching checkpoint for each profile.
