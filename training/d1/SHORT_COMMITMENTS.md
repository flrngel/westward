# Short driving commitments

D1 chooses a maneuver from the current feasible menu. These experiments compare yielding with the available forward maneuver for four control ticks (0.8 s). They address a labeling error in which a maneuver was judged by what happened if it continued past the next opportunity to brake.

The detached evaluator restores the same traffic and vehicle state before each action. First it checks whether each arm can brake to rest after four ticks. Then it restores the initial state again and compares the same two actions followed by 24 seconds with an identical traffic-responsive controller. Input image hashes, instrument samples, applied control receipts and actor geometry are verified during replay. A safety incident attributable to advancing remains a yield target. If the reference continuation is incomplete, it cannot establish that an advance paid off. Additional 2.2-second trials in the fresh corpus flag hazards beyond the short commitment.

The camera montage, camera reconstruction, vehicle instruments, feasible paths and static navigation are the driver's inputs. Operator geometry, privileged follower controls and future travel are used only to label examples. Dataset partitions use disjoint traffic seeds. The scored commute seed does not appear in any partition.

The frozen D1 answer representation, its original maneuver logits and features from the current road scene feed a small learned residual. It applies only to supported yield/advance menus. All other decisions retain the reference behavior. Candidate selection uses measured downstream progress, dangerous releases and agreement on previously verified decisions. A small physical drive and a complete, unassisted drive are still needed to assess the selected checkpoint.

For a fresh corpus, run `fresh_preferences.py` to join the images and two physical replay passes. Then run `fit_short_preference.py` using the reference D1 head and reference decision corpus. Use `fit_archived_short.py` to train on previously encoded camera decisions after their new physical continuations have been replayed. Each script describes its arguments with `--help`.

## Matching a checkpoint's camera input

The commute recorder accepts `--decision-input-schema road` for checkpoints trained before rear brake lamp observations were added. This retains cameras, onboard reconstruction, vehicle instruments and static navigation. The operator can still inspect reconstructed lamps. The default for new runs, `road-and-brake-lamps`, adds lamp state to individual road users and explains that observation in the D1 prompt. The selected schema is recorded alongside the checkpoint hash and is inherited when resuming. A recorded comparison should state both.

A second experiment audits the next three minutes after a recorded ten-second choice. It replays the original commands and checks the frame, wheel distance, remaining route distance and incident counters on every tick. At the decision it also requires the original eight-camera JPEG and the native model montage to match their recorded hashes. Camera exposure order matters for animated vehicles. Supply any known cold browser starts when replaying the original sessions. A mismatching image or unsafe original action supplies no training target.

The shared lane-following controller begins only after the ten recorded seconds. It measures both branch orders, checks for incidents, and records arrival times at the same absolute 25 m route marks. These delayed outcomes describe the shared continuation. They do not establish how D1 itself drives for three minutes. A candidate still needs a prospective native comparison and a complete commute.
