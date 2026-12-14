# Passing decisions on the original completed-route D1

The base checkpoint is the context-100 maneuver head from the 2,317-second Burnside to Nike drive. Collect examples with the same camera perception, localization, safety constraints, pedal and steering controllers. The only extra input is the optional passing-lane description computed from ordinary navigation and onboard observations. The simulator referee is available at git revision ad1c39e33ed2ef84d5d6b0f99ac347810508efa8. Run the dev server from that revision for collection only. No simulator observations enter the deployed head.

The incumbent_pass_cases.py collector saves the original camera and instrument history from the bridge on separate training, validation and test traffic. A through-only policy places the vehicle in the training scene. It never drives an evaluation. Each supervised decision has an actual D1 input image and menu, plus independent simulator outcomes for the two legal actions. A simulator teacher continues each arm for 120 seconds. Both orders must agree. A 120-second deadline caps the observed arrival cost at each station. Both-censored stations give no evidence. These returns measure the teacher continuation and cannot guarantee later D1 behavior.

The fit_incumbent_pass.py trainer fits the relative logits of the existing D1 through and pass options from its frozen vision-language state and onboard evidence. Choose regularization and whether to restrict the learned preference to reducing pass odds by leaving out individual training seeds. Validate and test on disjoint traffic and reload every selected decision from disk. A checkpoint is emitted only when the recorded return requirements pass. The original head runs unchanged in the absence of a trained overlay.

The physical transfer test records both policies on seeds 367021 and 439031 from departure through 160 seconds with the same factual input schema, actual OpenCV binary, guard and dynamics. At least one pair must gain 50 meters at both 120 and 160 seconds. Neither pair can lose more than 10 meters. All four runs must be incident-free and the first control difference must be attributable to a different D1 decision on identical input. Run grade_native_pass_transfer.py from the referee revision with the root, original checkpoint, learned checkpoint and --head-file pass-preference.safetensors. A passing candidate then runs the unassisted 61583 commute from frame zero and is graded by nike_goal.py. This seed is excluded from training.

## Additional route coverage

The incumbent_route_cases.py collector replays the six entry sections per seed from the broad-area opportunity study. It regenerates the old control sequence, then requires the same physical placement at each supervised decision. Every camera and onboard instrument tick is processed by the completed-route harness from the section start. The learner receives only its own processed images and decision menus. A physically clear lane may remain unavailable to this estimator. Such a window correctly contributes no supervised action. Pass the resulting corpus to fit_incumbent_pass.py with --sections alongside the bridge collection. Traffic seeds are disjoint across both sources and the two physical transfer drives.

## Keeping the original model input

The pass-return cost experiment preserves the original D1 camera image, text, legal paths and decision cadence. A separate numerical readout receives only the usable length of an already offered passing lane, its travel time at the current or posted pace, and its relation to the mapped light. The original D1 maneuver head still runs. A learned residual can reduce an optional pass preference relative to the original best forward maneuver. It has no effect on mandatory merges or any choice the original D1 made to stay, brake or yield. Training and live data exclude simulator labels, seeds and route station from the readout.

For training, pair downstream arrival times under independently repeated legal actions. Keep the label separate from the camera features. Use the prior physical-clock archive with negative section IDs excluded to avoid importing native continuations from a different policy. Add measured examples from the original bridge camera placements. Traffic groups stay separate. fit_passing_cost.py evaluates a smooth estimator. fit_conditional_pass_cost.py with --bounded selects small regions of supported feature values using leave-one-traffic-seed-out returns. Each region must preserve helpful passes outside the fit and must abstain beyond the passing lengths and travel times represented in its own training cases. The static score assumes three possible native logit margins. It is a screening measure, never a claimed trip-time saving. Reload the safetensors file before comparing actual independent local drives.

The collect_original_lanes.py recorder follows the entire original steering and pedal tape in each independent section. At every native decision it checks for a new optional pass, including choices outside the initial scout's time windows. It reproduces the original placement and controls before recording. Each example contains the actual reconstructed input, the camera hash and separate repeated 120-second physical outcomes. A completed receipt with zero supported choices is retained as a measured absence. fit_passing_cost.cases accepts this optional section corpus and replaces duplicate physical decisions with the original-camera example.

fit_queue_preference.py tests whether an already legal pass should receive a positive preference. It measures traffic along both camera-derived lane tangents and keeps missing speed or visibility separate from observed motion. Selection uses leave-one-traffic-seed-out physical returns. On the initial 56 training, 14 validation and 12 test cases, neither of the two adequately populated groups supported an advantage across independent training seeds. No learned preference or checkpoint was deployed from those observations.

The bend audit joins 15,814 photographed teacher decisions and their subsequent three seconds of motion across six independent traffic seeds. It isolates ordinary forward trajectories for which the navigation curvature limit is the binding constraint. On 143 photographed exposures, the verified teacher went at least 0.9 m/s faster for the future horizon without exceeding 1.9 m/s² lateral acceleration or the existing posted/40 mph ceiling. Repeated exposures on one bend are dependent. study_bend_envelope.py is diagnostic only and leaves the curvature and speed limits unchanged.

The optional road-checked-return experiment retains the original D1 prompt and all original inputs. It offers a walking-speed return to the through lane only at an observed green, outside the crossing, when the entire maneuver and stop fit upstream of the line. The original trajectory and adjacent, rear and forward braking checks still apply. The red variant was rejected. In one independent stopped scene the original planner offered only yield. Seven consecutive camera observations supported this alternative. Three separately restored physical trials at the beginning, middle and end of that one opening preserved rear headway, stayed on the road and had zero contacts and red crossings. A detached instructor's result cannot establish that D1 will choose the return. grade_upstream_return.py traces the actual model vote and applied control from a continuous original-camera drive.

fit_bend_envelope.py pairs physically measured future yaw, lateral acceleration and wheel speed with the local itinerary and current onboard measurements. No future or simulator data enters inference. Training holds whole 250 m road sections out across the four fitting traffic seeds. The loaded model reproduced all 427 prediction values. On separate traffic it changed 26 of 72 validation estimates and 22 of 67 test estimates, with no increase above the corresponding measured physical cornering bound. These cases are eligible photographed decisions and are not an estimate of full-trip travel time. A checkpoint can provide this corrected road-curvature estimate for a previously allowed through trajectory. The simulator's posted speed, 40 mph ceiling, existing 2.1 m/s² lateral constraint, brake law, road-user checks, and D1 maneuver choice all still apply. Re-run the trajectory sweep and check its actual predicted lateral acceleration before presenting it to D1. No checkpoint means the original behavior.

study_withheld_path.py measures where a camera planner offered only yield while an independently driven teacher advanced along the same lateral path for three seconds. Across six clean route drives it found 323 occupied-path vetoes in 30 different 250 m sections and 167 standing-queue vetoes in 16 sections. The instructor's actual speed profile may differ. These observations identify which reconstructions warrant a time-aligned road-user check. They do not establish that the denied path was safe. A separate actual D1 intervention on seed 11003 replaced its first nearly tied discretionary yield with its legal slow-for-traffic alternative. It gained 2.24 m at 60 seconds but lost 6.80 m at 120 seconds. Both arms were clean. This result did not support suppressing that yield.

label_body_motion.py associates 9,384 recent multi-camera body tracks with unambiguous physical road users in a replay of the original browser. Held-camera evaluations compare the recorded through path, continued lane travel and stationary ego against the actor's actual time-aligned boxes. The fitted body-motion proposal improved mean displacement on both held traffic seeds but those selected cases contained no true physical overlaps. One training fold also lost a previously detected real overlap. The model was rejected. No road-user track or occupancy veto was removed.

In the stopped training scene D1 actually chose the checked return with probability 0.855 on the original shared frame. The model aborted 2.6 seconds later. A rear-gap check was comparing a point behind the ego with the receiving lane's center at the front axle despite the ego's changing heading. Two rear cameras observed the separating painted stripe. The detached physical replay showed the vetoing car's center 3.195 m outside the receiving lane's center, with its entire body outside for the following 2.2 seconds. The second trailing vehicle was centered in the receiver. The road-registered-return experiment preserves the second car's restriction. For a previously committed upstream return, the first car is treated as following in the old lane only if its entire body and forecast remain beyond the observed stripe in both rear views, with distance for a full service stop. Both vehicles still participate in the trajectory collision checks.

calibrate_body_occupancy.py checks that motion hypothesis over the ego's continuous normal braking-to-acceleration range and the full visible lane. A 0.65 m extra uncertainty margin preserved all training overlaps and reduced nine explicit forward vetoes there. A held-out training fold lost a real overlap, and on test traffic false alerts increased. The guarded model remains unchanged.

Two separately trained queue-motion estimators use the recent image size and range changes of the same aligned lead vehicle across both windshields, plus onboard wheel speed and yaw. The unconstrained speed estimate overstated one moving leader on validation. The classifier alone mistook one test leader for a continuously rolling leader. A rolling floor of 1.30 m/s supported by both fits on two consecutive exposures had zero false starts in the four-seed cross-validation (32 approvals), validation (11) and test (14). Separate original native drives produced two repeated approvals on one moving car among 55 eligible comparisons. Neither occurred during a native queue veto. The 625 exported predictions reproduced both original fits.

An opt-in checkpoint can reopen only an otherwise denied straight-ahead queue path after repeating the full physical path check, retaining enough room to stop behind a stationary leader. Applying the original safety conditions leaves four opportunities on the original 180-second training drive on seed 11003 and none on the three independent short native recordings. The physical intervention on 11003 therefore measures whether the integrated model affects driving at all. It is not independent evidence of improved trip time.

After replaying all 42 independent physical road sections from their starts on the original cameras, the joint pass decision corpus had 60 training, 16 validation and 14 test choices with usable physical returns. Neither the reduced pass preference nor the increased queue-pass preference passed leave-seed-out evaluation. The near-signal candidate suppressed one beneficial pass and caused up to 24.5 seconds of simulated delay. No checkpoint was issued from these fits.

The original D1 completed a separate continuous training drive on 11003 in 2,182.75 seconds, with an odometer reading of 14,428 m. The clean instructor on the same initial traffic took 1,805.1 seconds. They encountered different traffic after their actions diverged. From 10 to 12 km the student spent 175.6 seconds more. Between 11.75 and 12 km it spent 68 seconds moving and 3.4 stopped, compared with 17.6 and zero. The camera reported a close leader on every ordinary forward decision there, and the navigation map had no adjacent through lane. Only six distinct optional-change windows occurred across the entire original native route, and none in its slow 6–12 km sectors. These observations motivate verifying the leading traffic and upstream lane opportunities before changing driving commands.

A separate browser replay verified all 10,914 native controls and instruments against the complete training drive. It matched 1,093 surrounding-traffic witnesses. On Southwest Walker Road between 11.25 and 12 km, the same physical vehicle led on 1,105 of 1,116 close and slow observations; 1,088 had a leader within 20 m moving below 7 m/s. No observation in these three sections had the mapped 90 m of usable adjacent through lane required for a pass. The convoy is real. The driver should retain its following envelope there. Station and physical actor IDs in this audit exist solely to explain observed delays.

In the 180-second physical queue intervention on 11003 the loaded pair of motion models produced two genuinely different D1 decisions. At frame 6576 the original held position while the candidate chose its newly eligible checked forward path. Both drives were clean, but the candidate finished 23.13 m behind. The camera estimate transferred to the model while the expected route benefit did not. This checkpoint was not promoted. The registered rear-lane fix independently changed the chosen maneuver on 152009 from abort to continue at frame 5268. A further rear conflict arose 0.2 seconds later. It gained only 0.14 m over the full 180-second comparison, so it also failed its physical transfer criterion.

## Short commitments and route clocks

The receiving-lane experiment on independent seed 152009 changed the initial abort at frame 5268. Holding at the next rear conflict for 0.6 seconds merely led to a later abort. The 60-second gain was 0.772 m. The physical training controller could settle a 3.4 m/s return ahead of the line in 4.4 seconds with upstream stopping reserve, but the first green alone did not suffice in any of 14 independent physical placements.

The option-clock collector replays every original wheel sample and periodic traffic witness up to the sampled native choices. The detached referee at a30c68f evaluates holding and advancing for 0.8 seconds in both orders, checking a separate brake-to-stop profile and the times to four downstream distances under a common 48-second continuation. Interrupted collection can reuse verified rows while replaying the whole prefix. The D1 fitter verifies every usable image, choice and distribution before learning any residual. The 100 original choices produced 58 usable training labels, 11 validation and 14 test. None of the 14 test examples had a material clock difference. The fitted head gained no held-out time and was withheld.

Reproducing the middle soft-target policy from all 121 local examples generated the same weights as the original context-60 fit. It changed an actual D1 decision at frame 2520 on 439031, but gained only 0.005 m after 160 seconds. It made no change in 150 seconds on 481091. Both paired comparisons were clean. The original complete-trip model is retained.

The native pass archive restores the original overtake wording and reopens the hashed camera material used for 70 paired physical choices. It excludes cases unavailable to the production planner. The local fitter uses the actual D1 probability ratio, forward distance and speed advantage, and two components learned inside each training fold from D1's answer vectors. The best aggregate leave-traffic-out improvement was 97.615 seconds across 47 training choices. The same fit lost 13.54 seconds on a useful pass, over the preset three-second loss tolerance. None of the nine fits qualified. The 13 validation and 10 test choices did not select the model.

A selective refit only changes an optional overtake that D1 already ranked first, when the learned alternative leads by at least a calibrated log-odds margin. The adjustment redistributes the original pair's probability without altering yield or changing the legal menu. Training selected 12 coefficients, a penalty of 0.12 and a margin of 0.5 by leaving out complete traffic seeds. Across 47 held-out training predictions, eight actions changed with no measured loss and six seeds had material gains. Validation changed four of 13 actions and test changed two of ten. The largest loss was 2.72 seconds in validation. The sum of per-seed mean benefits was 9.427 seconds in validation and 10.36 in test. These are paired branch clocks. They cannot be added to predict a commute. Export flattens the fitted column-major basis into contiguous row-major storage and checks all weights and all 70 native decisions again on reload.

The R423 six-exposure rear model did improve one physical drive on independent seed 152009. At the first different command on the shared camera exposure at frame 5112 D1 chose the checked return with probability 0.854. It settled after 4.4 seconds and gained 173.371 m by 180 seconds without incident. The remaining placements rejected this candidate. The training fold had three approvals with adequate rear room but one detached continuation later left its lane. Neither validation nor test approved a return. No production checkpoint was issued. The 23 placements include one validation replacement. In Chrome seed 363017 collided well before the original Node photograph. Running that teacher directly in the browser twice did not reproduce the opening. Seed 353017 was the first reachable replacement on the reserved validation list. Its recorded rear conflict was retained. No branch from this exercise enters the scored drive.

The R426 policy combined the conditional overtake penalty with an independently fitted through-traffic speed predictor. The first command difference against pass-only occurred at frame 1968 on both development departures. At 160 seconds it gained 172.149 m over the original on 367021 but lost 81.528 m on 439031. Both comparisons were clean. It failed the second-seed limit of 10 m. The R434 inverse-response fit used the teacher's actual first 0.2 seconds of wheel motion and the sustained 0.6-second response instead of treating its later speed as a present setpoint. No setting met four-traffic cross-validation. A confidence cutoff of 0.95 produced two new braking shortfalls at full scale, and 0.975 left no actions.

Adding a further 0.5 m stationary-object margin to the through-traffic fit left just two teacher traffic folds with measurable improvements or losses. One had worse wheel tracking. This diagnostic did not change any runtime policy.

In a fresh paired MLX departure on 367021, D1 replaced a right-lane change with slow_for_traffic on the same raw observation, image, text and vehicle history at frame 1212. Both arms were clean. The selective model gained 12.311 m by 120 seconds and 85.135 m by 160 seconds. This is the development screen for the unassisted frame-zero evaluation.

A separate rolling-gap model compares an early accelerator release with the current request. Direct imitation of wheel acceleration failed on seed 8421. A model of the actual residual speed margin at the next physics interval instead predicted 58 effective reductions in braking shortfall among 60 large corrections in leave-traffic-out evaluation. All nine validation, four test and 17 independent native corrections reduced estimated shortfall. The model reloaded with identical predictions for all 6,581 examples. It can propose a lower setpoint down to current speed only on an already allowed through path. It must pass a fresh trajectory sweep and still requires D1 to choose through travel. Estimated next-step reserve does not establish improved arrival time.

The R433 full evaluation reached 7,052.597 m in exactly 108,000 physics ticks. No incident was recorded. Every camera hash and applied control over the 9,000 intervals matched the failed R379 drive. audit_pass_equivalence.py independently reconstructs the eligible camera inputs, recomputes original D1 answer probabilities and compares only the two pass readouts. On the R433 tape it identified 12 eligible opportunities among 2,751 D1 decisions, with zero changed choices under R379. Use this to screen duplicate pass-only evaluations on the same engine before paying the cost of another drive. A replay can reject an unchanged candidate. It cannot certify any arrival or rule out changes due to a new camera or controller.

R437 reduced the accelerator on the same observed rolling trajectory at frame 420 of the 367021 development recording. The first throttle command changed from 0.501 to 0.2556. The original, selective and combined policies all remained clean for 160 seconds. The combined one gained 100.305 m over the selective one and 185.440 m over the original. A separate full evaluation is required.

## Finite camera range and the actual queue

R437 failed at 7,056.114 m after 1,800 seconds, without a safety event. It first changed the scored accelerator at frame 612. In both R433 and R437, the independent physical witness recorded a stationary vehicle ahead and stationary cross traffic blocking the exit at every two-second observation for more than ten minutes. R437 had 132 sampled green indications during that interval. The vehicle had no clear path. This is evaluation evidence only. Neither traffic behavior nor signal logic changed.

The earlier point estimate overstated the number of verified throttle releases. When an actor leaves the 30 m sweep, its absence gives a lower bound on clearance. It does not imply the actor has stopped at exactly 30 m. interval_clearance.py separates the 4,960 measurements with identifiable signs from 879 missing initial leaders and 742 ambiguous intervals. For R437, only two of 17 independent native changes had a certain improvement under these bounds. The held-out teacher counts remained nine of nine and four of four. The subsequent fit trained only on confirmed signs. It did not meet the required precision and was withheld.

Treating every unmeasured trajectory as absence of positive evidence also failed. At its most permissive tested threshold the classifier made only ten certain corrections among 55 changes. A separate self-supervised fit predicted an actual brake command within 1.2 seconds on 43 of 57 held-out training exposures. It predicted only three of seven correctly on the two other departures. No driving checkpoint was deployed from these fits.

## Control duration and queue response

Compare the sustained (0.8 second) and actual one-control (0.2 second) branches before fitting compressed D1 context. On independent seed 11003 the preferred action changed sign at two traffic decisions. The through-only fit therefore preserves the full D1 prompt when slowing for other vehicles. R484 passed four native reload paths. It matched 800 controls and 200 model calls against R454 on 367021. The measured 14.7 seconds across training folds are separate local alternatives. Neither separate evaluation set showed a measured time gain.

The R487 tracking coefficient uses acceleration sustained over 0.2 and 0.6 seconds of the instructor's wheel history. It can soften a drop in acceleration only on an existing D1 through choice below 5 m/s with an opening gap confirmed by both front cameras. The original speed target, the first swept path interval and a full braking reserve behind a stationary vehicle all limit the change. Nine training examples across three traffic seeds and eight validation and test examples are a small sample. The fitted gain reached its upper bound. Independent native replay verified 7,523 prior through commands, with 97 changed accelerator or brake demands and no measured stopping shortfall. A maneuver vote and a subsequent control are distinct events.

## Oblique inbound traffic

Physical replay of R470 detected the collision at tick 88,024. The conflicting car had stopped at an angle at the end of an inbound ramp. A nearly parallel camera box and a noisy velocity estimate can initially project a crossing vehicle away from the lane. The revised planner also considers the direction of an inbound one-way road from navigation and reserves braking room when an observed motor vehicle approaches the junction on that road. One missing camera interval retains the last position advanced by wheel odometry. The original signal, pedestrian and lead-vehicle limits remain binding.

On 15,814 instructor observations this second hypothesis affected five observations in one encounter on 152009. On 13,264 independent native observations it made no change. On the archived failure the first earlier brake would be at 87,876. Replaying those fixed observations only verifies the onset of braking. Subsequent camera exposures would change in a new physical drive.

## Positive pedal demand before a planned stop

On a checked D1 approach that holds a brake reserve, the original gain selector switched back to full demand at a speed error of about 2.9 m/s. In R491 the largest jump for a 0.01 m/s change at zero measured acceleration was 0.9165 m/s². R499 fits the clipped response directly with equal weights per traffic seed, and uses it until the smallest allowed gain reaches saturation. Its largest jump on the same sweep was 0.00972 m/s². Legacy checkpoints retain their original domain. The checks still prohibit increasing positive acceleration or changing braking.

With `fit_reserve_response.py --inertial --continuous`, 100 independent teaching examples yielded a lower mean absolute acceleration error than the constant gain on all four leave-one-traffic-out folds. On 14 and 19 held-out examples it reduced the constant's 0.852 and 0.748 m/s² to 0.742 and 0.669. The same extension to ordinary through traffic lost to the constant on 17389, so it was excluded. These errors measure tracking on archived camera observations only.

## Apparent sideways motion in oblique views

On independent seed 11003, 647 of 829 moving, yield-only observations had a predicted overlap. Some distant cars appeared to slide across their own long axis. An initial attempt to correct both forward and lateral speed regressed on independent traffic. R503 fits only lateral motion. Its inputs are the raw camera body and measured velocity used by the planner, before display smoothing. A new forecaster is opt-in per checkpoint. It keeps the first quarter second, never changes the longitudinal rate, and adds 35 cm of uncertainty for the full sweep. It excludes crosswalks, nearby junctions, active corner hazards, vulnerable road users, existing curved predictions and directly ahead traffic.

Run `training/d1/fit_oblique_motion.py ROOT PARENT OUT` against the independent archive. There were 15 matched training observations spread over four traffic seeds. Leave-one-seed-out mean displacement errors improved for each. On two and three matched examples in validation, one-second displacement error fell from 13.25 to 4.41 m and from 8.73 to 7.37 m. These samples are sparse and the residuals remain large. The offline native replays identified five potential releases across two seeds. No newly missed overlap appeared against the paired physical boxes or on the released primary sweeps against all observed traffic. The comparison samples every 200 ms with a 12 cm physical margin. It cannot certify a changed trajectory.

## Lane center beside a wide shoulder

On an independent passing-lane approach the divider and curb were 4.10 m apart with a 3.20 m lane pitch. Steering halfway between them shifted the intended path by 45 cm towards the curb. A post can obscure a signal completely from a slightly different lateral position. R497 stopped without a visible controlling light and failed the old pace screen after 537 s. The driver must still stop when the governing light is unknown.

R505 estimates the center from the observed inner divider and half the adjacent lane pitch, projected across the camera section. It blends that estimate with the original center only after the change settles and both paint and outer edge are registered. Each adjusted sample must remain at least 1.25 m inside both boundaries. The collision and traffic-light checks still apply. No street, signal index, timing or scored replay enters the fit.

Use `fit_outer_lane.py ROOT PARENT OUT`. The 2,396 paired training points span 1,077 exposures. The fit weights each exposure equally within each traffic seed. Mean absolute lateral error against the instructor's future motion dropped on every held-out training fold. On 329 and 206 separate validation exposures the mean fell from 38.3 to 23.2 cm and from 70.7 to 44.1 cm respectively. These results measure lateral prediction. They do not demonstrate that a signal remains visible throughout a new drive.

## Disagreements between the next command and the next decision

R507 examined 456 training inputs. Of the 264 with physical labels, 25 had a measurement different from the prior longer branch. Four reversed sign. Two changes that looked favorable over four controls lost 2.2 and 2.0 seconds when only the first command changed. Keeping the full prompt for predicted contacts inside the planner horizon alone still changed actions on two pairs that failed physical verification.

R508 uses `fit_compact_motion.py --moving --dual-horizon --exact TICKS`. When both measurements exist it fits the smaller benefit if signs agree and the original full D1 probability otherwise. A safety rejection at either duration takes precedence. Selection scores both clocks and uses the larger loss and the smaller net benefit. An exposure with one measurement contributes that same observation to each comparison. It does not count as two examples.

The shortened slow-traffic input also requires enough space for a stationary vehicle after a 1.4 s headway and a 3.4 m/s² stop, plus time to contact beyond the 3 s plan and the 0.8 s decision window. D1 still receives the camera image and the complete packed road data. Ambiguous answers go back through the full prompt.

The fitted readout used 456 training, 67 validation and 114 test slots. All 637 decisions reloaded. Only one training branch explains the entire 12.7 s cross-validation gain. Validation changed one unpaired creep decision and test changed none. No independent time improvement was established by the offline readout. The before and after prompt times of 481 and 268 ms are archived medians for the two D1 formats on sampled inputs. They exclude retries and perception.

## Repeated calls for the same through maneuver

The 11003 development drive contains 547 through decisions prompted solely by a change in target speed. All 547 stayed on the through path. Adding or dropping the optional keep-right path alone caused 418 more calls, of which one changed the maneuver. Do not unconditionally suppress menu events.

Run `fit_through_interval.py ROOT PARENT OUT --menu` on a calibrated stop-line parent. The trainer searches 54 combinations of speed, headway, menu and elapsed time. It counts both omitted and newly introduced calls and rejects a schedule if the retained maneuver disagrees with a recorded choice. The new extension applies only to an existing D1 through decision, with a new legal path and a new control command computed on every exposure. Lane changes, hazards, signal changes, new conflicts and loss of the through path still trigger reevaluation.

On the original development recordings the selected schedule saved 708 calls over countdown reuse. It saved 144 more calls across five held-out recordings relative to their 1,223 countdown calls. Neither group had a recorded choice mismatch. This playback substitutes logged actions at newly scheduled queries and cannot prove the next D1 choice or the elapsed time in closed loop. Measure those separately on the live model.

### Maintaining signal visibility in the outer lane

A dark upright can project onto the traffic light in the last metres before
the bar. An unmodified instructor tape on development seed 11003 reproduced
this at frames 16320, 16332 and 16344. The view became unknown at 3.42 m
and stayed unknown through entry. A 30 cm steering target toward the
obstruction lost three observations even earlier.

The active view experiment uses a single matched overhead light with a
narrow vertical silhouette spanning its full height. Two consecutive
front-camera exposures can move the steering target inward up to 30 cm,
retaining at least 1.25 m to the estimated edge. The normal swept path,
braking checks and light association still apply. A hidden light provides
no permission to go. This only operates with outer-lane calibration, leaves
the observed boundaries intact and drops on a blind flank or a nearby
vulnerable road user on that side.

For the focused physical check, replay the independent instructor from the
bridge through frame 16116. Keep the pedals and use pure pursuit on the
straight approach from the wheel-estimated starting lateral position with
the mast detector and slew limit active. The first two detections were at
16176 and 16188. Actual normalized steering peaked at 0.028. The original
light reader reported a visible green from 16128 through 16344 including all
three missing exposures. There were no contacts, collisions or red entries.
This checks optics and steering in one instructor branch. A complete D1
commute still requires separate assessment.

### Camera range on a bend

A car overlapping the forward bumper's straight projection may be one lane away along the checked wheel path. The new optional arc-lead weights fit the difference between that projection and the nearest measured obstacle across the next second on four separate instructor drives. The target includes new occupants. It ends at 30 m. A second visible body in the curved lane limits the estimate.

Use `fit_arc_lead.py ROOT PARENT OUT`. The original plan must already be feasible. A second sweep keeps the same lane, actual camera tracks and forecasts. The learned distance is treated as a stationary obstacle, and the pedal request must continue to decelerate. D1 can still refuse the plan.

Training excluded all evaluation traffic. With each training seed removed in turn, the change qualified on 24 recorded frames, including 21 on a separate native run sharing one of those seeds. Two independent recordings each had one additional qualifying frame. No corrected distance exceeded measured clearance on those proposals. None required more stopping room than the physical reference afforded. The sample is small and these are single-exposure checks. They cannot establish a route time improvement.

### A brake pulse on a missing detection

At one independent bridge exposure both windshield ranges disappeared. The car was moving at 4.63 m/s and the coasting estimate treated the lead as stationary. An offline browser replay measured 3.99 m/s of lead motion over the next 0.2 seconds. The original range remains a hard input.

Run `fit_brake_onset.py ROOT PARENT OUT` to learn the smaller instructor acceleration over the next 0.2 and 0.6 seconds. The readout can soften only the onset of a strong brake request. Keep at least 0.85 m/s² of requested deceleration, an extra metre beyond a two-exposure stationary stopping reserve, both windshield limits, and a second sweep. A warning lamp, occupied corner or stop requirement prevents use. All camera tracks and D1's maneuver vote remain active.

Four training traffic folds yielded six proposed changes. Two withheld instructor recordings yielded three more. The original camera policy gave 21 changes on native recordings, nine on independent traffic. Every group reduced total squared error, with zero new measured moving-lead shortfalls and zero stationary stopping shortfalls on the proposed steps. Native error uses an offline clearance reference. Instructor error uses the actual wheel response. Neither score estimates travel time.

### Stopping after one camera interval

On the independent full native drive, 555 of 1,309 strong braking samples followed by renewed acceleration within one second coincided with a projected conflict. These counts align each pedal command with the **following** instrument window. A conflict sampled at 1.25 seconds was serialized as 1.2 and missed the earlier reserve menu.

The optional short-approach head uses actual instructor wheel changes over 0.2 and 0.6 seconds. It fits a conservative first step, charging four times as much for excessive demand. A second residual can only reduce acceleration during the ordinary half-second approach. Training uses four independent camera drives and checks pixel identity against their motion traces. Both candidate requests reduced aggregate squared error on each leave-one-drive-out split and each of the two development drives. The development drives also informed the choice of conservative loss. This measures proposed pedal demand before the trajectory check. It cannot establish a time saving.

The planner looks up the actual quarter-second conflict sample, retains the complete actor forecasts and checks a stop over the full three-second horizon. The additional target competes only after the ordinary accelerating approach has failed or was unavailable. D1 retains the choice of braking or taking a checked short approach. Existing checkpoints keep the previous menu.

### A moving queue before a distant signal

An opening queue can be visible before the cameras confirm the next light. The optional third queue coefficient applies only after D1 selects the checked approach to a still-required stop more than 18 m away. It requires current observations of a receding lead, both windshields at or above 2 m/s, a low target under 5 m/s, a stationary-lead reserve and room in the first swept path interval. It never changes the stop line, light, maneuver or target speed. The final controller still enforces the stop envelope.

Use fit_queue_tracking.py with --approach and a parent fitted with --opening. Give each training trip the same total weight to avoid counting consecutive frames as independent restarts. The initial fit was small (seven eligible frames from three trips). On seven separate development exposures, five predictions improved and cumulative absolute acceleration error decreased by 0.138 m/s². The other development drive had no eligible frames. On a separate native control tape, the 30 eligible steps had no new shortfall against measured swept traffic. This is a candidate for live comparison, with insufficient data to infer a trip-time improvement.

### Tempering renewed throttle

The optional pedal preview fits the difference between the existing accelerator demand and the lower of the instructor's next 0.2 and 0.6 seconds of average acceleration. It uses 168 paired exposures from four development drives. A proposed reduction is bounded by 0.85 m/s² and never changes the sign of demand. It applies only within 30 m of an observed leader. The controller repeats the entire traffic and pavement check before D1 sees the option, because a slower path can conflict with a following vehicle. There is no change to braking, the stop line or the speed target.

The sum of absolute acceleration error decreased on every excluded training drive and the two development drives. The latter contained 62 eligible observations and 16 changes, with a combined error reduction of 3.04 m/s². Those drives informed the range restriction. The older native control tape identified 317 possible changes before repeating the trajectory checks. A live paired comparison is needed to measure their effect on progress.

### Parallel traffic

The pedal preview lost 0.064 m over 60 s and 2.704 m over 130 s on two live comparisons. The latter had 32 changes. Reviewing consecutive brake and throttle requests exposed a different source of delay. A car in the next lane can trigger a front corner warning even when every trajectory check clears the through lane.

The optional parallel clearance fit uses the minimum separation from traffic sampled at 0.2 s over each proposed three-second path. Only offline supervision sees the other vehicles' measured poses. The independent development drives had 57 supported exposures, including five prior vetoes, with 0.79 m minimum separation. The policy requires a 1.1 m estimate, current front wide evidence and two separate motion checks at 0.125 s intervals with 0.55 m additional clearance. Only the through path outside junctions is eligible. All normal trajectory constraints and D1 selection remain active. Repeated frames on one pass are correlated, and the recorded traffic cannot react to a hypothetical new control. Live paired results take precedence.

### Lateral motion at closest approach

In a 130 s bridge departure, D1 accepted the parallel option after 3.2 s. It ultimately lost 41.84 m. The following independent experiment starts from the earlier complete-trip checkpoint, without that option.

Run `fit_meeting_history.py ROOT PARENT OUT` on the paired camera archive. The robust fit learns lane-relative displacement and yaw at the projected encounter, from 2,509 matched tracks sampled over six training drives. Multiple exposures of a track contribute. The model uses at most six observations, integrated wheel speed and yaw, and reconstructed lane tangents. The original forecast still covers the immediate approach. The longer correction applies to straight-line extrapolations only, retains measured range and longitudinal speed, and adds at least 0.35 m of pose uncertainty. The planner repeats the sweep of the entire scene at 125 ms intervals before showing D1 the option.

On supported development observations, mean absolute error relative to constant lane offset and constant relative yaw changed from 0.212 to 0.201 m and 2.65 to 1.18 degrees. These figures cover the motion fit, including scenes later excluded from replanning. Correcting an already curved forecast failed the clearance check. Restricting the readout to linear forecasts yielded 42 potential changes across excluded training drives and development, minimum measured separation 0.686 m on the archived traffic. These data informed the restrictions. A changed path can alter the reaction of other vehicles.

### Moving queue preview

The closest-approach model turned a pair of yields into through decisions on development seed 503047. Strong deceleration followed by acceleration within one second fell from 28 to 18 samples, but both vehicles stopped at the same queue. It lost 3 mm at 55 s.

The independent queue experiment supervises the next D1 through-path pedal demand with a weighted average of the observed wheel acceleration over 0.2, 0.6, 1 and 1.2 seconds. The observed motion of the nearest physical obstruction over the next second sets an offline ceiling. Only camera and instrument estimates and the current road plan are used in the car. Increasing a positive demand requires agreement from two front views of an opening gap, braking room and space inside the original speed target. A second three-second sweep includes the adjusted first interval. Other maneuvers and the speed target are unchanged.

Run `fit_queue_preview.py ROOT PARENT OUT`. Every excluded training drive and both development instructors had less absolute error. In 520 proposed changes on native archives, no demand increase exceeded the measured next-step reserve. Native 11003 overlaps a training instructor seed and is diagnostic. The readout cannot predict a change of leader or the reaction of other traffic to the new path. Test with the live model before interpreting any time benefit.

### Optional pass beside rolling traffic

The queue preview changed accelerator demand on development seed 439031, but stopped at the same light 0.013 m behind the parent after 160 seconds. Use the original heads for the next experiment.

Run `fit_pass_flow.py SRC PARENT OUT` on the 70 paired native options with the R433 selective pass parent. Condition a positive log-odds residual on D1 preferring a through action. Require agreement between the recent range trend and tracked vehicle motion, no observed blockage in the receiving lane, and all original path checks. The learner sees opening gaps as counterexamples. At deployment, with under 1.5 seconds of headway, it declines to add preference if both estimates say the lead vehicle is pulling away. Existing pass choices still use the original selective margin. No completion time, seed or map location is exposed at inference.

The initial fit including pass winners never intervened. Restricting to through choices lost up to 10.24 seconds per comparison in cross-validation. The headway check was developed on training traffic. The final model has nine relevant training examples. It changed seven training choices under leave-one-traffic-out fitting and two test choices on one traffic seed. No validation choice changed. All of these splits were examined during exploration. This evidence justifies a separate physical trial, with no claim of a trip-time gain.

### Verifying depth directly from two windshield images

The rolling-pass head changed a through choice on a matched view on 503033 but stopped 0.003 m behind at 55 s. The first 509033 comparison mixed a bridge departure with a section start and was discarded. On a matched 2,040 m section it gained 4.47 m at 135 s, short of 5 m.

On the independent 11003 development archive, 287 of 380 strong through decelerations with measured range at speeds above 3 m/s had at least 1.5 m more physical clearance than the reported range. The comparison uses the closest body along the checked camera path now and at 0.2, 0.4, 0.6 and 1 second. A conservative estimate can be desirable. This count alone says nothing about which braking decisions can be safely changed.

Run `fit_visual_reserve.py ROOT PARENT OUT` with scikit-learn 1.6.1 and the original context-100 head. The trainer checks the source camera and sweep archives. It projects a strip along the planned path in the same front-main and front-narrow pixels D1 receives. Two views improve clearance discrimination over the same estimator given only the first 25 instrument, path and detection features. Training covers 10,969 observations on four seeds. All exposures of each seed, including both 11003 trajectories, leave the training set together for cross-validation. Every probability is checked against a compact, pickle-free export.

On 2,946 development instructor rows, area under the ROC curve rose from 0.97634 to 0.99022. On 2,892 separate native D1 examples it rose from 0.97874 to 0.99563. These sets were explored during development. The classifier cannot infer that the lane will stay open. Only ten independent native exposures and no development instructor exposures qualified for a second path check. Among 62 cross-validated training proposals, 61 came from the same traffic seed. None exceeded the measured clearance in those archives.

The optional model revisits an already admitted through path only. It leaves the recorded range, all actors, D1 image, control frequency and original stopping rules intact. A bounded first-interval target requires room to stop behind a stationary obstacle at the revised range and another full trajectory sweep. The next interval needs fresh visual support. The original model still ranks the legal maneuvers. An actual drive is required to measure time and safety.

### Hold a near corner across a range jump

On 507013 the image reserve model reduced brake by 0.2383 on the first matching view and gained 2.274 m over two seconds. At 55 seconds it was 0.394 m behind. In the subsequent frame-zero score attempt no reserve proposal was used before a collision at 1,101.6 s and 3,309.568 m. The candidate failed. The vehicle had been nearly stationary for 352 seconds.

Three consecutive zero-range readings were followed by a sudden 46.11 m windshield range while the front-right corner still showed 0.14 m clearance. The previous plan admitted an easing maneuver. Keep a near bumper measurement for three more 5 Hz intervals if a tight corner remains visible at crawling speed. This does not depend on a track identifier. It suppresses forward choices only and retains all original checks for backing up.

The logged ranges triggered the hold. In a two-second physical branch from the affected frame the camera again measured 0.14 m and the maneuver was unavailable. The car held the brake with no incident. The rerendered camera hash differed, so this is a regression check only. The blocked junction was not resolved by this safety change.

### Learning a pedal adjustment against rolling traffic

The static depth check supplied no new proposals in the failed score run. A second experiment keeps the original measured range and compares pedal demand against the speed of the nearest obstruction along the path over one second. The offline target uses the slowest apparent motion at four time offsets, including cut-ins. Each sample compares the original response with a reachable alternative. An increase is a positive label only if it reduces absolute acceleration error with margin and stays inside the measured braking reserve. A first classifier for any positive residual frequently overshot the useful change and was rejected.

Use `fit_moving_reserve.py ROOT PARENT OUT` with the context-100 head and scikit-learn 1.6.1. It checks all 2,958 probabilities after exporting the trees. Inputs include the original two patches, tracked body and closing-speed estimates, headway and acceleration. Inference tests an additional 0.5 m of range error and 0.5 m/s of lead-speed error together. The same planner must verify the revised through path with all actors present. Rejected alternatives leave D1's original menu unchanged.

The four held-out training folds proposed 64 changes. Of those, 26 increased absolute prediction error. The aggregate absolute error fell by 10.10 m/s², summed over samples. The two development instructors produced two changes. The separate native tapes produced 51 proposals, six with worse predictions. None of those changes exceeded the measured reserve offline. Most of the training support was from one seed, and development traffic guided the choice of constraints. Replay can reject a model but cannot certify a faster or incident-free drive.

### Approaching the rear of a slower vehicle

The rolling response gained 8.27 m after 55 s on 503011. At two seconds after the first action it had gained only 0.068 m, missing the 0.2 m check. It then lost 8.45 m on 507013 after a pass and abort. Reusing the selective pass head on that same camera and prompt changed the maneuver at frame 1488 and recovered 8.52 m. The combined model still stopped behind the illuminated rear of a bus and the pace screen ended the score attempt at 459.2 s and 942.49 m.

Run `fit_cut_in.py ROOT PARENT OUT` to train a conservative approach model. Six camera observations, wheel speed and yaw, the reconstructed body, lane and relative motion predict a rear edge within 1.4 m of the lane center over one second. Check actual matched vehicle positions offline at 0.2 s steps. Ambiguous identities are excluded. The model may only reduce the planner's current upper speed. All stopping and path checks remain active. On 1,761 leave-one-seed-out examples, 31 proposed reductions corresponded to 31 measured close approaches. On 559 independent examples there were nine proposals, including one false alarm. Unmatched bodies may behave differently. The model had no qualifying reduction on the stalled tape. Repeating that drive cannot demonstrate an improvement.

### Following a moving queue

A short reverse and a steered crawl did not clear the stationary bus on a diagnostic branch. A rear vehicle still occupied the swept path. The experiment was removed.

The original rolling reserve rarely changed a moving queue at moderate speed. Use `fit_moving_reserve.py ROOT PARENT OUT --flow` to include five more camera recordings from the native policy. Penalize steps which would run short of braking distance and weight unambiguous differences in acceleration more heavily. The policy checks simultaneous 0.6 m range and 0.6 m/s lead-speed errors, the existing moving headway, observed hazards, the speed ceiling and a new trajectory sweep. The two rolling heads are mutually exclusive. No traffic ID, measured future motion or route station enters either model.

With each training seed removed in turn, 230 proposed steps improved aggregate absolute demand error with no measured braking shortfall. The 295 native development samples yielded 29 proposals, one worse than the original and none outside measured reserve. These are development results. The training mix, loss and score threshold were selected using these tapes. Repeated exposures in a queue are correlated. The pass calibration is added separately after the pedal fit.

### Cost of rejoining at a signal

On 507013 the new rolling head with the original pass fit gained about 16 m in 30 s but finished 8.22 m behind after taking a short passing lane, trying to return and aborting the return. On 503047 both cars stopped at the same queue within 1 cm.

Run `fit_signal_pass_cost.py SRC PARENT OUT` with the paired native arrivals and a selective pass checkpoint. Fit the log odds of a useful pass when D1 favors overtaking on the right and that lane ends near the light. Use a soft win per traffic seed and symmetric prior counts. The residual cannot change a return, ordinary cruise, yield or mandatory merge. It can shift only the pass and through probabilities within the original correction bound. The five training seeds yielded one additional changed decision worth 23.7 s when omitting its seed from this term. The original head was frozen and had seen these observations. Neither held-out split had any additional action changes, so a live paired test is essential.

### Timing an opposing vehicle on a bend

The signal adjustment kept the yield probability unchanged and flipped an optional right pass to proceed with the same D1 picture and prompt on 507013. The car recovered 8.25 m versus the failed pass. This put it back at the ordinary queue rather than demonstrating a trip gain.

Run `fit_meeting_forest.py ROOT PARENT OUT` to estimate offset and heading at closest approach with two absolute-error regressors. At junctions at least one observation must contain multiple cameras. Retain the raw forecast through the immediate approach, the current fitted shape, the longitudinal prediction and the other actors. Check the alternative path every 125 ms with at least 0.35 m extra uncertainty. Only linear forecasts can be revised. D1 still chooses whether to proceed.

On excluded training traffic the mean lateral error fell from 0.566 to 0.494 m and orientation error from 14.66 to 2.48 degrees. Development errors fell from 0.621 to 0.500 m and from 16.84 to 4.19 degrees. Sixty-five changed proposals across both checks had at least 0.636 m recorded separation. The offline replay assumes other traffic follows its recorded trajectory.

### D1 preference between waiting and a checked stop

The completed model had no learned correction for menus containing `slow_for_traffic`. A fixed replay of other vehicles is particularly unreliable for a hypothetical stop. A following vehicle can keep moving even after the counterfactual ego has stopped. Instead, fork the training simulator and let all traffic respond. Use the training referee at fad2046, with a separate driver checkout.

1. Run `exact_motion_sites.py ROOT PREVIOUS --url REFEREE` with the original native development tapes.
2. Run `collect_checked_roll.py ROOT PREVIOUS EXTRA --url REFEREE` to include close votes for creeping as well as waiting. The comparison reproduces the original applied command before branching. Each arm drives for one observation, then separately verifies a stop over 5.2 s and measures up to 48 s of matched progress. Both orders must repeat.
3. Run `fit_checked_roll.py PREVIOUS EXTRA ORIGINAL OUT`. Fit the residual on top of D1's log odds. Use first arrival, the last two observed markers and the stopping and continuation checks. The model only adjusts near ties for the offered half-second accelerating approach. The maximum multiplier is 1.4. It cannot introduce new paths, steer, override a stop line or see the referee.

Thirty-eight additional physical pairs yielded 52 qualifying training examples with the earlier archive, plus 11 validation and 13 test examples. Omitting one training seed at a time changed only two decisions, both on the same traffic seed. The original validation and test splits changed six, with zero failed physical checks on the changed pairs and just 0.3 s total gain at the last two markers. These sites informed model design. Their time differences are local comparisons and cannot be added to predict a trip duration.

### The first brake interval after a yield

The rolling preference did not transfer. Replacing creep with the slower checked approach cost 4.98 m over 135 seconds on 509033. The second comparison on 509017 ended 46.50 m behind. Its first differing command had the same image and different track IDs in the prompt, so it cannot isolate the vote. Both arms were incident-free. Keep this preference out of the next checkpoint.

Use `fit_yield_profile.py ROOT PARENT OUT` to estimate the lower tail of physical separation over the first second of a yield. Compare against every body in the training replay, including trailing traffic. The initial 0.2 s uses a deceleration of 1.1 m/s² followed by four service-braking intervals. A longer forced-stop replay would treat following vehicles as if they never responded. The estimator does not predict full-stop safety.

The driver still yields with a zero-speed target and no throttle. Only the first braking interval for a distant predicted motor conflict is adjustable. Exclude tight flanks, substantial curvature, turns, stop lines, imminent hazards and rear conflicts. Require the original stationary stopping distance with one extra observation available, and keep the independent lead reserve. Consecutive braking uses the original controller. No simulator features or position labels enter the model.

### Joint opposing-vehicle motion

The first-interval yield profile had 154 proposals on excluded training tapes and 58 on development tapes. The minimum one-second separation was 0.416 m. Against the original D1 on 509033 the first changed command kept the same yield decision and image. The car covered 3.125 m more in 135 s without an incident. This is a small result on one traffic section.

An expanded preference experiment added 42 pairs for near-tie choices. On the development test at one site the rolling option was 0.2 s earlier at the first marker but 32.1 s later at the last two. Penalizing late losses still gave a negative aggregate on omitted training traffic and a failed proof. Do not promote this adjustment.

Use `fit_motion_context.py ROOT PARENT OUT` with the original maneuver head. The three regressors learn the next 1.6 s of lane-relative offset, longitudinal travel and heading from camera box history, the lane, neighboring objects and vehicle motion. No operator position enters the features. Match training identities only for labels. For an approaching vehicle in the opposing lane, require multiple exposures and consistent longitudinal rates. Retain the original first second. The original longitudinal speed and the learned speed must each pass an additional swept check against all actors with at least 0.55 m extra uncertainty on the revised body. The original D1 prompt and its action menu still decide the maneuver from the checked paths.

The fit used 20,398 examples across five traffic seeds. Hold out 509033 from this fit. On 8,853 supported development samples the mean absolute errors relative to constant velocity and orientation fell from 0.465 to 0.267 m laterally, 4.428 to 2.587 m longitudinally and 2.953 to 1.518 degrees. Across leave-one-seed-out and development checks the 31 revised proposals had minimum measured separation of 0.686 m under replay. These are calibration results. Traffic can respond differently in a new drive.

### Shorter camera decisions on Apple Silicon

The joint motion fit changed yield to proceed on frame 204 of withheld 509033. The new car ended in a queue 253.72 m behind after 135 seconds, without an incident. Do not promote this checkpoint on the basis of box accuracy alone.

Use `compact_activations.py --brief` and `fit_compact_motion.py --brief --moving --dual-horizon` with the same three independent physical archives as the two-horizon experiment. The summary retains the original D1 image, sensor-derived lead, road condition, six most relevant actors, predicted conflicts and feasible endpoints. It omits arbitrary track numbers and some reconstruction detail. The full structured observation remains available to the safety checks. Low speed and complex maneuvers retain the original full model request. A close vote triggers a second request with all the details. The recorder writes the exact short text, its token count and whether D1 also read the original state under `roadBrief`. The existing model call counter counts decision events.

The new image-conditioned readout trained on 456 examples. The 67 validation and 114 test decisions retained their prior choices with zero unsafe changes. In the paired prompt timing sample the median input dropped from 2,932 to 923 tokens and median model time from 612 to 203 ms. This excludes retries, full-only requests and camera processing. There were 47 retries on 129 short reads in training and 18 on 72 short reads across the two independent splits. Reloaded D1 matched the recorded probabilities for the full, short, retry, changed and test examples. Only a fresh closed-loop recording measures a driving benefit.

### Checking prompt changes against both physical commands

On seed 507013 the shorter input combined with calibrated intent duration (R799) reduced controller time from 121.65 to 97.47 seconds over the same 55 simulated seconds. The cars ended level. This is a 19.9 percent reduction in host compute time. Neither the simulator clock nor the route speed changed.

The first latency-oriented fit left ten changes without matched physical evidence. Use `collect_d1_switch.py ROOT REPORT PAIRS --url URL` on independent camera tapes and the original training browser with physical branching enabled. Replay the original instrument sequence, check the selected command, then fork the actual two controls under discussion. The second control can itself be a moving plan. Repeat each pair and verify a braking trajectory followed by a separate 48-second continuation. Score only changes with the same camera, menu, query and original D1 response. One new branch lost half a second and one old hold failed its braking test.

Pass `--prefer-latency --switches REPORT PAIRS` to the short-prompt fit. Within five percent of the best sum of local timing gains on omitted training traffic, prefer lower estimated compute cost. R800 required 20 rereads among 129 short requests. Its 11 changed decisions in cross-validation all had repeated measurements and passed the physical checks. One example accounted for 12.7 of the 14.7 summed seconds. Validation changed one creep with no measured advantage. Test changed none. A separate 200 ms replay of the leading example subsequently lost 1.3 s. Do not promote this fit on its provisional gain. These tapes informed development and do not establish a completion time.

### D1 renewal while slowing in a queue

A narrowing distance to the same bar kept triggering a new full-image decision every 200 ms, including when the pending choice was still to approach that bar. Calibrate this case separately with `fit_through_interval.py ROOT MENU_CHECKPOINT OUT --approach`. The additional hold applies only to a changed countdown, a previously selected approach and a freshly feasible path. It ends on a new signal, hazard, maneuver beyond the original in-lane alternatives or an inconsistent stopping position. The pedal loop still gets new images, closing rates and constraints five times per second.

Compared with the menu interval, the selected duration (up to 1.6 s) saved another 217 requests in training playback and 83 of 1,079 on the five development recordings. No held maneuver differed from the logged choice. Playback can count the cost of a new request but cannot predict its answer. Use a fresh closed-loop run to measure actual timing and safety.

### Test the first command before crediting a sustained decision

A short commitment can reverse the outcome of the same proposed maneuver. On training traffic 11003 at frame 9792 the old 800 ms rollout gave a 12.7 s advantage to proceeding. The exact first 200 ms command lost 1.3 s with the same camera exposure and prior. Both alternatives had passed the stop check. This finding disqualifies the provisional R800 timing result.

Use `measure_first_step.py ROOT NATIVE PAIRS --paired CLOCK_A CLOCK_B --url URL` with the training fork. This adds 139 repeated physical pairs on four separate traffic seeds for through and stop choices. The earlier one-step dataset already covers reduced-speed choices. Give the resulting directory to `fit_compact_motion.py` with `--first-step PAIRS`, the earlier `--exact` directory, `--switches`, `--brief --moving --dual-horizon --prefer-latency`. Preserve each original training split. An excluded branch gives no immediate time target. A conflicting preference retains the full-context target. Require measured evidence on every changed sample, check both horizons and keep the larger per-sample loss.

Eleven sites across the three splits showed opposing time preferences. The revised R805 omitted-seed fit retained ten changes, with no missing support, rejected move or observed timing loss. Its shorter and longer local clocks gained 0.9 and 2.3 s respectively in aggregate. Validation had one neutral change and test had none. All five live D1 reload cases matched the stored probabilities. The result measures local control choices and requires independent journey timing.

### Rechecking a sharp brake onset

R805 did reduce wall time in the 55 s departure from 121.65 to 99.57 s with the same progress. Its complete deadline trial stopped at 9,333.74 m in 1,800 seconds. It spent 620.8 s below 1 mph including a long queue at the end. Neither fewer D1 calls nor the improved local timing test translated to an earlier arrival.

Run `fit_rate_recovery.py ROOT PARENT OUT` to estimate whether a smaller first brake demand will better match measured forward clearance. The model uses the two windshield observations, camera-track velocity and forecasts, headway, wheel motion and current straight trajectory. Training uses a separate physical sweep of every body at four offsets over a second. A positive label must reduce acceleration error without a braking shortfall. Every revised demand must still decelerate, remain within the following limit, allow a stop for a stationary object, and pass a new swept trajectory test. The D1 maneuver must still be through travel. Brake lights, crossing hazards, turns and lane changes exclude this adjustment.

With each seed omitted in turn, 57 suggestions included ten larger errors and no measured shortfall. On the separate development tapes 11 of 190 eligible observations changed, each reducing measured error. This is a small sample and the recorded traffic could behave differently in response to changed motion.

### Unintended crawl after compressing a camera prompt

The brake-onset change left all 675 controls unchanged at the SW Walker test on 509017. With that change set aside, combining the shorter prompt and interval with the previous bend and queue model (R808) lost 6.54 m against R604 in a 55 s drive on 503011. At frame 708 the shorter prompt made creep more likely than the checked braking approach. The original input on exactly the same image and options still chose the approach.

Use `--protect-creep` during first-command calibration. The residual fits a forward option against yield and cannot independently adjust the odds of a third action. Reject a configuration if the new winning action is creep with no measured time gain. Applying this check during selection and on each exported split increased the uncertainty margin from 0.08 to 0.12. On omitted training seeds the extra five full reads eliminated both unsupported crawl preferences while preserving the measured 0.9 s aggregate. The development clip helped identify the failure and cannot independently establish generalization.

### A fast pass across the hood

R809 gained 14.91 m on the 55 s development drive relative to the original D1. The full drive reached 10,391.96 m at 1,563.8 s and ended in a collision. A vehicle gained rapidly on the right and crossed the nose. Waiting for a confirmed in-lane leader left less than two metres at the first brake command.

Independent traffic tapes yielded 595 training and 956 development observations of faster vehicles to the side. Only two training observations went from at least 1.5 m of lateral clearance to less than 1.3 m within 1.6 s while longitudinally close. There was insufficient support for a classifier. R811 keeps the R809 weights and adds a conservative pedal limit. Require simultaneous side and windshield sightings, a fitted silhouette turning in and measured transverse motion toward the corridor. Limit longitudinal demand while time to lateral encroachment is within the stopping horizon. D1 selects the maneuver.

The reserve was inactive on all 16 independent tapes. In a separate 25-second diagnostic starting at frame 93300 the original ran into the vehicle at frame 93828. The revised driver braked at 93780 and 93792, waited and resumed to 35.85 mph. The branch warms tracks again and is only a regression check. It cannot establish independent sensitivity or count as a trip.

### Braking distance after a proposed control interval

Run `fit_clearance_budget.py ROOT PARENT OUT` with the R811 parent (R809 weights). The estimator rates four possible changes to the longitudinal target on an existing, allowed through path. It sees the windshield and narrow camera strips, the reconstructed nearest bodies relative to that path, onboard motion and the distance that would be needed to stop after the proposed command. It has no access to the simulation clock, traffic seed, absolute station or physical labels during use.

For supervision, measure clearance to the nearest body along the same lane now and at four future offsets out to one second. Give the boundary credit for moving away only up to the lowest rate consistent with all four checks and never faster than the current ego speed. These are offline estimates of braking room. Other vehicles can change motion when the driver changes its command.

The threshold of 0.99 was the first tested value with at least 0.25 m of extra clearance on all selected omitted-traffic examples. It covered 98 of 1,452 eligible training exposures across five seeds. Twelve of 337 development exposures qualified across four seeds. Minimum offline margins were 1.71 m and 2.14 m. These counts precede the live sweep and checks for competing adjustments. They are not estimates of time saved.

Even when the posterior supports a change, require room at the original range for a stationary object after the next exposure and an additional quarter second using 6.4 m/s² braking. Retain the independent confirmed-leader limit, required stops, full trajectory check, original curve speed cap and D1 maneuver authority. The next observation recalculates the proposal.

For the paired development check, `grade_camera_pair.py --start-m 6925` requires both clips to start at 6,925 m. The default is still a bridge departure. The full journey gate remains frame zero only.

### Coasting into surplus headway

R811 removed the freeway collision in a fresh frame-zero drive. It reached 12,216.88 m at 1,800 s. Continuing to 2,400 s showed a separate failure. A bus blocked SW Walker Road across several green phases, with stationary cars between it and the camera. Progress ended at 12,304.96 m. All incident counters and off-road time remained zero. The run still missed the objective.

R812 gained less than half a metre on the approach in development traffic 481093 and finished 3.41 m behind after 82 s. Do not use this checkpoint as the incumbent. Re-fitting the yield response on the R811 parent (R813) left every command unchanged on traffic 29443 for 55 seconds.

Use `fit_clearance_budget.py --coast` to select only targets at or below current speed when a substantial brake demand coincides with surplus following room. The classifier still trains on all independent budget examples. Calibrate the cutoff on this subset of the omitted traffic, keeping all the original hard limits. At 0.90, 128 of 255 qualifying observations on excluded training drives and 17 of 65 on development drives were supported. The minimum offline braking margins were 0.88 and 1.50 m respectively. Count progress at multiple approach distances before the stop to distinguish earlier arrivals from a different standstill gap.

### A repeated yield is a different prediction problem

R814 activated on three exposures on development traffic 503011. The driver reached 200 m 0.2 s earlier but 250 and 300 m 0.4 and 0.2 s later respectively. It was level at the light after 55 seconds. Keep the R811 model.

A separate audit of the 1.25 s conflict sample found only 15 additional decelerating paths that passed a reconstructed full-stop check on independent tapes. That does not establish a useful return for the extra option. Leave the maneuver menu intact.

Run `fit_conflict_braking.py ROOT PARENT OUT` to calibrate a lighter brake application after D1 or its guard has already selected yield. Each example projects 1.1 m/s² deceleration down the yield path for six consecutive observations. Measure the minimum separation to all replayed physical bodies, including rear traffic. Fit the lower tenth percentile using camera geometry, range, the motion forecast and vehicle instruments. The online policy revisits the estimate every 200 ms and retains a zero-speed target. It cannot open another maneuver or add throttle.

Unrestricted forecasts missed overlaps when a vehicle approached from behind or the lane bent away. Require a forward conflict within one metre of the longitudinal axis, room at the current speed to stop after the next exposure, the original lead reserve, no crossing hazard, and at least 0.90 m predicted separation. The controller retains emergency braking and signal constraints. Out of the supported proposals, 91 on omitted training traffic and 21 on separate development traffic coincided with recorded yields. The minimum measured separation across supported proposals was 0.78 m and 0.99 m respectively. A scripted alternative cannot account for how traffic will react.

R817 changed a brake command on the original frame 576 in traffic 481091. Over 75 s starting at 3,900 m the clean run gained 0.313 m. This missed the 3 m development target. Keep the existing braking policy.

### Independent clocks for missing approaches

The exact archive contains only 57 of 109 sustained slow-for-traffic decisions. A join left the sustained result in both columns for the other 52, so the two-horizon check could confirm itself. Identify the source of each observation before training. An unmeasured first command now stays unknown. Refit without the missing rows as a control (R819). The omitted-traffic timing score remained +0.9 s. This is a diagnostic, not a measured trip gain.

For R818 use `measure_first_step.py ROOT NATIVE OUT --paired PAIR_A PAIR_B --missing-slow EXACT --url URL` to request just those missing decisions. Supply OUT as `--slow-step` alongside `--first-step` and `--exact` in the compact motion fit. Match the pixels, complete D1 query, state, answer probabilities and legal actions before combining two durations. The archive has 45 training, four validation and three test sites. Drive 61583 contributes no examples.

Repeated physical trials found six matching nonzero directions, one reversal and 45 comparisons with at least one tie. The sustained 5.7 s and 4.9 s advantages on training drive 11003 both became ties for a single command. All 248 sustained sites now have a first command. Omitted training traffic changed seven decisions, with zero unsupported changes, unsafe changes or measured losses. Gains summed to 0.9 s on first commands and 2.0 s on sustained choices. Reloaded D1 probabilities matched exactly on five camera inputs covering the compact prompt, original prompt, changed vote, reread and separate test traffic.

### One-second following response

The R818 checkpoint gained 14.91 m on training comparison traffic 503011 versus the original completed-route D1. It tied the later R604 distance with 118 model calls instead of 121. The first different control versus R811 was at 317.4 s. With identical camera and prompt, D1 went from yield to proceed. By 6 km the trip had fallen 256 seconds behind. At the 1,800 s deadline R818 had covered 9,335.896 m with no incidents. Keep the corrected data process and reject the weights for driving.

Run `fit_follow_window.py ROOT PARENT OUT --clearance-examples CACHE` with the image descriptors produced by `fit_clearance_budget.py`. R821 uses the stronger R811 commute checkpoint as the parent, with the same response weights as the first fit. A constant-acceleration projection estimates how much demand can be sustained for one second before the nearest physical body would consume normal headway. The training target also preserves the first command’s braking reserve using the minimum of the measured corridor clearances. The online regressor sees only the camera strips, reconstructed traffic, instruments and itinerary constraints. Its estimate cannot add a maneuver. A changed target still needs a fresh sweep on the same legal trajectory and a D1 vote.

The first projection came within 0.247 m of consuming the measured reserve on an omitted training drive, below the required 0.25 m. Limit changes to 1 m/s² above the prior response and 0.65 m/s² above the larger of the observed and requested accelerations. With those limits, mean absolute error on the one-second acceleration target fell from 0.940 to 0.711 m/s² across 206 selected omitted-traffic examples and from 1.399 to 1.029 m/s² across 41 development examples. The respective minimum braking margins were 0.293 and 0.295 m. Average changes in pedal demand grew by 0.003 and 0.022 m/s² respectively. The model reloaded with identical predictions to numerical tolerance. These results measure the proposed commands before the final path and D1 checks.

R821 changed the physical command on frame 180 on the original camera view. On the 75 s drive in 481091 the gain at the end was only 0.371 m. Both arms were clean. The small improvement did not reach 3 m.

### Rechecking an active through decision when a hazard disappears

Replaying the independent D1 recordings found 774 of 775 speed-change requests and 413 of 415 time-to-contact transitions repeated the previous vote. A static replay cannot tell us how D1 would have answered a newly scheduled request.

Run `fit_through_interval.py ROOT PARENT OUT --release` with the R811 parent. The last three settings calibrate how long a previous D1 through decision may remain in force, the minimum time gap and whether to include within-lane menu changes. An active maneuver can continue only on the freshly checked through path. A new urgent hazard, imminent conflict, mandatory stop, lateral maneuver or signal change remains a reason to recheck. Clearing the previous hazard updates the observed context so it can trigger again. It does not reset D1's decision time.

On nine training tapes the selected setting cut the modeled number of calls from 4,873 to 4,645. On five development tapes the count fell from 996 to 924. No recorded maneuver transition was missed. The maximum age for this additional check was 1.2 seconds. The next comparison measures the actual model query count and progress in a live drive.

The original 503011 drive had 118 D1 calls. R823 made 94 with identical controls, camera views and end position through 55 seconds. On the loaded machine the recorded components took 101.2 seconds versus 87.6 for the archived parent. A lower request count alone does not establish a wall-time reduction.

### Holding a stop decision at a visible amber

On that approach D1 confirmed a single stop ten times as its distance counted down. Run `fit_through_interval.py ROOT PARENT OUT --amber` with R823 as the parent. A fresh amber sighting, the same stopping position consistent with wheel motion, no crossing or hazard, and a currently permitted approach are all required. D1 must have already chosen to stop. A change to the signal or a commitment to clear the intersection invalidates that hold. The new calibration selected a 1.2 s horizon and an 18 m minimum distance. It saved another 32 calls in the training replay and six in development without missing a recorded transition. The speed and braking envelopes still update at 5 Hz.

R824 made 86 requests on the 55 s comparison, preserving the 275 controls. The full-route trial began at the bridge. The pace screen terminated it after 1,473.8 s at 9,525.24 m. All 7,369 input hashes and commands matched R811 through the cutoff, with 2,661 calls instead of 3,152. This improves scheduling efficiency only. The route is still unfinished.

### Damping a reversal in pedal demand

Run the follow-window fit with `--damped` on the R824 parent to bring either direction of a demand change closer to the acceleration actually measured. A smaller request may reduce new throttle by up to 1 m/s². The speed target stays on the same side of the pedal gain transition. A larger request must pass the original following checks, including the measured braking margin on every omitted and development example. Both require the same checked through path and a D1 vote.

Among the selected examples the mean absolute error against the one-second target fell from 1.95 to 1.41 m/s² on omitted training traffic and 1.85 to 1.39 on development. Mean changes from measured acceleration fell by 0.71 and 0.73 m/s². For decreased throttle, report inherited shortfalls as well. Of the original commands 53 and 17 had less than the required 0.25 m extra braking margin. This fell to 47 and 16 after the changes. Every remaining shortfall improved, but some still exceeded 13 m. These are hypothetical fixed-traffic sweeps. A live paired trial must establish the actual effect. No direct model output bypasses the final hard bounds.

On 481091, 75 seconds from 3,900 m, the live R826 candidate gained 4.33 m over the R811 checkpoint. The first changed command came on frame 180 with the same camera input. Both arms were clean.

### Extending the following labels beyond the preview

A no-hit at the end of a 30 m path means **at least** 30 m. Treating it as a body at 30 m can make a moving car look as if it slowed down. For instance the five measurements on instructor traffic 8421 at frame 32928 were 23.113, 26.206, 29.198, 30 and 30 m. Extending the preview placed the last two readings at 32.156 and 38.186 m. The one-second target changed from −3.20 to −0.51 m/s².

Build the original follow-window examples, then run `extend_follow_sweeps.py ROOT EXAMPLES EXTENDED`. This step is offline only. At 8 m/s or above it registers overlapping future camera paths against the original pose, accepting up to 60 m of connected pavement. A changed nearest body or a failed join leaves the old target in place. Each accepted swept measurement must still reproduce the original supervision when clipped to 30 m. A cut-in during the interval still limits braking room. No future frames, physical poses, identities or measured clearances enter the driver.

Of 3,328 capped windows in the independent archive, 2,748 permitted a longer measurement and 1,988 acceleration labels changed by over 0.01 m/s². An independent rebuild matched all arrays. Refitting `fit_follow_window.fit(EXTENDED, R824, OUT, damped=True)` reduced absolute error on the 229 selected omitted-source observations from 1.43 to 1.01 m/s² and on 78 development observations from 1.54 to 1.14. Nineteen and seven existing reserve shortfalls remained, all smaller. Comparisons are within this corrected label set. The new labels cannot establish a trip-time gain.

On the same original 11003 camera drive, five separately repeated 120 s lane comparisons in the long adjacent lane did not show consistent improvement. One shift ended 36.3 m ahead but its last shared arrival marker was only 0.2 s earlier. A shift 0.8 s later ended 1.9 m behind. Leave the D1 passing head unchanged.

### Testing a brake reduction against extended physical clearance

The unmodified camera often assigned zero velocity to an uncertain lead at road speed. In the independent 11003 native recording there were 189 such frames among 418 candidate improvements above 8 m/s. Only 12 of those 189 had matching ranges from both views. The majority cannot be treated as an opening lane.

Run `fit_coasting_window.py EXTENDED R827 OUT` with the corrected examples and their damped checkpoint. A classifier estimates whether the camera evidence supports holding the current speed for one more exposure with 2 m of spare braking room. The actual option keeps decelerating. It can reduce a braking request by at most 1.4 m/s² and requires surplus headway, a hard stop within the observed gap even with a stationary lead, a matching acceleration forecast and a repeated full trajectory sweep. A corroborated lead, a stop constraint or an active brake reserve excludes this adjustment. D1 still selects the maneuver.

At 0.90 confidence the offline test selected 68 observations across six omitted seeds and 11 across five development seeds. The smallest measured braking margins were 3.71 and 13.77 m. The corresponding absolute errors fell from 4.16 to 3.00 m/s² and 5.08 to 4.00. Predictions matched after reload. The measurements cover proposed adjustments on a fixed tape. Only the live comparison can validate progress.

R826 missed two consecutive route checkpoints and the operator screen stopped the run at 5,209.53 m in 957.6 seconds. R827 gained only 1.92 m on the independent 75 s comparison, below the 3 m requirement. R829 on the independent 509017 departure from 11,047 m finished 406.36 m behind the older R805 checkpoint over 135 s. The first action difference was a steering request at frame 24, long before the extra brake estimate at frame 1308. The earlier checkpoint also used different steering and tracking models. Use the matched R824 parent for the next test.

### Distinguishing a noisy center estimate from an actual turn

On the same straight start, the raw lane estimates at 3 and 6 m were both aligned with the body axis. Smoothing them with adjacent measurements moved the targets 2 and 3 cm to the left. The steering wheel and yaw rate both indicated a nearly straight trajectory. The shift changed the requested steering while the maneuver and accelerator stayed identical.

Run `fit_outward_curvature.py ROOT R824 OUT` on the original registered instructor recordings. The fit chooses how much of the spatial correction to retain if it would pull the first two lane samples farther away from **both** measured arcs. Require agreement between the wheel and gyro, avoid sharp bends and fade back to the original fit between 8 and 9 m/s. The lane edges, path occupancy tests, free speed, steering limits and D1 decision interface stay fixed.

The two earlier versions based on distance from the vehicle axis regressed steering error on at least one excluded drive and were rejected. The motion-based version selected zero additional displacement on those specific corrections in every fold. On 621 affected views the mean near-field center error fell from 16.84 to 15.11 cm and the mean absolute requested steering error against future motion from 17.34 to 16.18 degrees. Both errors decreased separately on all four omitted training drives and both development drives. These drives informed development, including rejection of the earlier variants. They are not a blind test.

On a matched 135-second departure from station 11,047 m with traffic 509017, R829 lost 3.46 m relative to R824. The first different control occurred at frame 1308. R836 gained 305.94 m of route progress against R824. The first difference at frame 24 came from steering on the same camera view. R836 still finished 96.96 m behind the older R805. All three comparisons were incident-free.

### Detecting support for a stronger steering correction

Use `fit_inward_lane.py ROOT R836 OUT` with the six registered instructor tapes. For each already smoothed center, check whether both the rack and gyro project beyond that correction in its direction. Require a small bend and a short horizon. Fit the fraction of the remaining distance to the nearer prediction. Keep the 18 cm total limit on each adjustment, preserve the measured edges and run the normal trajectory checks before D1 sees any candidate.

The objective balances center error and requested steering error against the next instructor arc, with a smaller penalty for moving the wheel. Four omitted-drive fits and two development drives each reduced all three errors. Both gains reached the 0.35 limit. Among 2,649 affected observations, mean absolute center error decreased from 22.23 to 16.33 cm. The error in requested steering decreased from 11.13 to 9.95 degrees. Mean absolute difference from the current wheel position fell from 10.68 to 9.33 degrees. These are offline errors on selected views, with no claim about arrival time.

The improved instructor fit did not transfer to the road. R840 lost 311.60 m relative to R836 over 135 seconds on 509017. R836 itself stopped at the operator pace screen after 714.4 seconds and 2,355.46 m from the bridge. Keep both candidates separate from the earlier queue parent.

### Deciding whether to keep crawling after traffic moves

Use the original sensor stream and the R824 D1 parent. In the recorded validation traffic, consecutive near ties between crawling and proceeding held the car near walking speed while the queue accelerated. The model now compares just these two options when the through command still leaves room to stop behind a stationary vehicle. The other votes retain their probability mass. No path is added and a changed winner must be the already checked through option. The maximum change in odds is a factor of 1.5.

The local trainer uses the first 1.2 seconds of future instructor travel as the target, measured against each camera plan. The input includes recent observed range growth. Training on all traffic overrepresented stopped and closing queues. Fitting only in the opening regime and replacing the instructor's previous pedal response with movement history reduces that mismatch. Four independent instructor trips supply the fit, with one omitted at a time. Two additional trips are used for development.

Run `collect_departure.py ROOT PAIRS --url REFEREE` with the training-only native option clock at fad2046, then `fit_departure.py ROOT PAIRS R824 OUT`. The collection checks only D1 votes close enough to change, including consecutive votes in the same queue. Replay both commands for one exposure in both orders with a separate stop check and a matched 48-second continuation. This checks local consequences without assuming that the next D1 vote will be the same. The physical arms share a continuation controller, so they cannot establish a full-drive improvement.

### Rechecking a sudden approach from the side

At frame 516 of the R836 camera drive on 509017, the left pillar's monocular fit changed from a 5.5 m truck to a 4.5 m car. The fitted center moved more than five metres in 200 ms. Tracking predicted 15.44 m/s of lateral approach. A detached physical replay of the exact camera commands measured about 1.1 m of lateral movement over the next second. A radial correction based only on apparent size harmed real approaches, including a vehicle moving at 12 m/s on instructor traffic 152003.

Use `fit_scale_motion.py ROOT PARENT OUT` on independent trips. Fit the component of apparent radial approach inconsistent with body heading, after confirming heading across at least three exposures in one camera and checking ground-contact drift. A genuine crossing on the native development tape was missed by an earlier proposal without a template-change check. Require both length and height to shrink, preserve the first half-second of motion and enlarge the forecast by 35 cm. Recheck the whole forward path twice using both the fitted and a partial correction. Creep, reverse, side maneuvers, tight corners and stop constraints keep the original forecasts. A successful recheck only makes the through path eligible for a D1 vote. All physical observations are confined to offline calibration.

The one-second displacement error decreased in four omitted training trips with 11 matched observations in total. Development error decreased from 10.32 to 5.90 m on five observations. Native replay error decreased from 8.77 to 5.94 m across 12. Only one blocked native forward plan cleared the stricter check. No physical body overlapped the sampled path with 20 cm extra clearance. This sample is small and cannot establish general crossing safety. R842 adds this fit and the departure residual to R836 while keeping the original D1 maneuver weights.

### Predict the approaching body's near edge in the lane frame

On development traffic 11003, 305 of 621 camera conflicts at speeds above 2 m/s involved oncoming vehicles. Projecting the original plan against the recorded physical trajectories indicated four unsafe plans in that subset. Actors may react differently once control changes. Keep the emergency checks and correct the longer-range camera forecast before asking D1.

Use `collect_separation.py ROOT DATA` on registered instructor and native drives with their detached physical replays. Pair camera bodies by dimensions and unambiguous proximity, measuring the near edge perpendicular to the observed lane at eight future horizons through three seconds. Use `fit_edge_motion.py DATA PARENT OUT` to fit the lower 15th percentile on five trips. At runtime the fit receives camera history, lane estimates and onboard motion only. Preserve the observed range rate, bound the edge by the current lateral offset, taper the yaw difference and reserve at least 50 cm of extra space. Retain the half-second raw forecast check and sweep a denser three-second path against all actors before allowing a D1 vote. Keep turns, active crossings, near-side approaches, stop constraints and lane changes out of this adjustment.

A first design failed on an adjacent car crossing from the right. Restrict the proposal to opposing traffic on the left and veto nearby vulnerable users and vehicles approaching from the right. With each training trip omitted in turn, mean absolute edge prediction error fell from 54.2 to 33.8 cm. On separate development data it fell from 51.3 to 34.3 cm. Two small omitted trips and some individual development trips regressed. On recorded plans 37 conflicts could be reconsidered, with at least 68.6 cm of sampled physical separation. These are correlated observations from historical trajectories, not independent successful maneuvers. R842 gained 8.93 m over R836 in a 135-second live window at station 11047 on 509017. R844 adds this edge model to R842.

### Train steering preview on both straight and uneven lane estimates

The earlier curvature fits only included examples where an isolated lane sample deviated from its neighbors. That excluded straight sections where the camera estimate as a whole shifted. Use `fit_tracking_preview.py ROOT PARENT OUT` with the four-coefficient lane model. Retain observations without an isolated deviation, and fit wheel and yaw contributions separately against independently recorded instructor paths. Weight measurements near the steering preview distance more heavily. Estimate motion at the center of gravity, including the offset from the rear axle. Blend by the time to the measurement, with at most 12 cm extra movement and 18 cm total. The planner retains observed edges and checks the adjusted path before D1 receives its choices.

With each of four training trips omitted in turn, steering error fell from 9.77 to 7.93 degrees over 2,018 eligible observations. On 1,071 separate development observations the mean absolute steering error fell from 9.80 to 7.84 degrees, mean center error from 19.96 to 13.98 cm and mean change from the measured wheel position from 9.41 to 6.86 degrees. These are comparisons to a recorded path and do not establish a faster drive. R845 fits this preview on R844. The 509017 test compares the combined changes against the prior R842 receipt.

### Expire the motion prediction before it introduces large lateral misses

The R845 steering fit gained 38.09 m on the independent 509017 drive over R842. In the full test, traffic came to a standstill by a crosswise car on West Burnside at 2,063.4 m. The run was stopped after more than 570 stationary seconds. R846 used the R805 rolling controller with the departure, scale and edge fits. The first reconsidered maneuver exposed a missing aligned sample count. After fixing the receipt and rerunning from rest, D1 selected proceed instead of yield at 125 s, gaining 79.66 m over R842 but losing 8.38 m against its actual parent. It was withheld.

On the four training trips the share of projected centers missing the instructor path by at least 3 cm more than the original center was under 1% at 0.4 s and over 25% at 1.2 s. Use `fit_preview_horizon.py ROOT PARENT OUT` on the four-coefficient lane model. Fit a continuous decay by time to the observed point, penalizing added errors above 2 cm. Refit both the projection and the decay with each training seed omitted. The selected fit uses the full contribution until 0.8 seconds and returns to spatial tracking by 1.2 seconds.

On the two separate trips the number of additional misses exceeding 3 cm fell from 188 to 110 relative to R845. The tradeoff is less average improvement in steering against the instructor than R845. Mean absolute wheel and center errors stayed lower than with the spatial parent on every omitted and development trip. These are recorded path metrics only. The independent 503011 departure test compares the entire model with the earlier clean Nike finisher and reports the R811 comparison separately.

### Brake lamps on an adjacent passing vehicle

R847 changed the through vote on 509017 at 120.2 s but lost 0.15 m to R824 by 135 s. R848 gained 15.71 m over R17 and 0.80 m over R811 on the 503011 departure. In the full evaluation a car passed on the right and braked at the junction. The lane-centered brake detector returned no lamps. The existing pass check required a positive forward gain and missed the subsequent slowdown. A front-right hazard triggered hard braking only one exposure before the collision at 591.8 s. The run failed.

Track an overtake using the side cameras. Inside a junction, if the same vehicle stops gaining, check for two bright lamps and a raised horizontal lamp in the corresponding front-wide box. Reserve stopping room as the side vehicle slows even before it turns into the ego lane. Preserve the original stronger brake when present. The observation expires after half a second without confirmation. No station, seed or physical actor coordinates are available to this check.

The sensor replay triggered on five exposures starting at 590.6 s and did not activate in the separate 11003 camera trip. The reconstructed branch from frame 35280 diverged before that point and did not exercise the change. Use a new run from frame zero to test the actual intervention. The evaluation trip supplied no model fitting examples.

### Final origin runs on 0.13.308

R850 repeated the full departure with R848 weights and the lamp check enabled. The first 2,953 commands matched R848. The next exposure at 590.6 s had identical camera and wheel inputs. The added observation changed throttle from 78.67% to zero and brake from zero to 39.12%. Both runs used the same steering angle at that instant. The earlier run collided 1.2 s later. R850 stopped and cleared the junction without contact.

The first 1,800 seconds covered 11,430.297 m. All 9,000 records matched the extended drive through that deadline. The extension reached the 10 m goal radius at 2,245.967 s with zero recorded incidents. That improves the previous local finish by 71.266 s. The time check failed.

R849 paired the R805 rolling controller with the learned steering preview, departure and template corrections, omitting the edge forecast. It gained 14.91 m over R17 in the independent 503011 window. The full run stalled behind traffic on the Beaverton-Tigard Freeway and ended at 9,966.083 m in 2,400 s. R851 refitted the preview without the opposing edge model on the R842 parent. The resulting steering coefficients exactly matched R848, and no opposing estimate had affected the 275-control 503011 window. Two consecutive late splits stopped its training screen at 4,778.379 m in 916.8 s. The screen provides no completion result.

Retain R850 as the best measured clean arrival. No candidate met the 30-minute objective. The [recorded evidence](../../docs/results/d1-original-harness/local-nike-61583.json) includes timings for each kilometre, the model and movie digests, the original deadline and continuation receipts, and a breakdown of time below 1 mph.

### R852 · Where R850 spent time

The [time audit](../../docs/results/d1-original-harness/compulsory-yields.json) replayed 11,230 R850 controls and 10,914 controls from a separate older drive on 11003. The evaluator checked the traffic at 1,124 and 1,093 recorded anchors respectively. Run the commands in `audit_yield_time.py` on a drive log with its adjacent result receipt. The physical replay runs after driving and never enters the model process.

Of 525 s below 1 mph on R850, only 46.6 s had a choice available and D1 yielding. Another 20.6 s had a different maneuver selected. The other 457.8 s offered only yield. In that last group, 232.6 s had a red or amber camera estimate. Of the remainder, 87 s had a nearby stationary vehicle, 18.8 s had moving traffic, another road user or a new incursion, 41.6 s lacked a usable preview, and 77.8 s had no body within the first 8 m of the preview across six samples. This last category still includes occlusions, turns and unverified signals. It is not permission to depart. Of 153.4 s attributed to a standing queue, 126.2 s had a nearby stationary vehicle. For 11003 this was 169.8 of 192.8 s.

The audit sweeps the ego rectangle with 17 cm margin along the first forward plan, falling back to the reconstructed lane when possible. It compares future boxes every 0.2 s through one second in the initial camera frame. A stationary vehicle is the first vehicle within 8 m whose center stays within 1 m of its original position. The wait table includes overlapping subtotals. The time budget is disjoint and assigns red and amber estimates first within mandatory waits. Its signed pace difference subtracts distance divided by the lower navigation speed or curve recommendation. Acceleration and braking take time, so this difference overstates possible savings.

At 1 mph or faster, without a mandatory hold, red or amber estimate or stop position, the physical sweep extended beyond 20 m for 1,055.167 s. D1 selected proceed with a target at least 2 mph above the ending speed for 398.2 s of this. For 43 s the target was more than 2 mph below speed and the camera estimated a gap under 18 m. The older 11003 trip also had 40.6 s of this disagreement. This provides a specific test for a range model without removing traffic constraints.

### R853 · Recognizing a short camera range on a clear preview

A small, separate gradient boosted classifier estimates whether the first 20 m of the reconstructed path stays clear of replayed bodies at six samples through one second. Features use the current main and wide camera measurements, reconstructed boxes relative to the lane, vehicle instruments and history through 0.8 s. Replay poses supply labels only. Clearance is capped at 30 m. This screen cannot certify a maneuver or predict how another road user would react to different pedals.

Fit 3,611 examples from 11 seeds, then set a strict threshold above all eligible negatives on 1,587 examples from four other seeds. The classifier requires a score above 0.957624846. The screen excludes red and amber estimates, stop positions, crossing and corner warnings, nearby junctions, occlusions, visible brake faces, and forward conflicts. It tests short camera ranges under 18 m where proceeding was feasible. The exported forest matched the training library on the calibration examples. Reloading preserved the arrays, and rebuilding from the final collector reproduced the same weights.

| Drive | Eligible braking samples with clear preview | Flagged while braking | Flagged with intrusion | Within stationary reserve while braking |
| --- | ---: | ---: | ---: | ---: |
| 363017, 160 s | 2 | 1 | 0 | 0 |
| 11003, earlier full drive | 105 | 61 | 0 | 3 |
| 61583, R850 development replay | 114 | 71 | 0 | 3 |

Each braking sample is one 0.2 s control with proceed selected and brake above 1%. Samples within a window are correlated. In the first R850 flag at 17.2 simulated seconds the camera retained 15.83 m. The minimum swept clearance through the next second was 29.107 m. The next exposure used a 16.32 m wide camera range. Of 71 flagged R850 braking samples, 27 had the wide camera alone as the shortest source and 24 carried an earlier range with no current source.

**Keep R850 unchanged.** On both full recordings only three flagged braking samples could coast for one tick and still meet the stationary stopping reserve at the original camera range. This check uses the logged speed, grade, drag and `following_speed_after_step`. Suppressing pedal commands at the end of the pipeline would discard that margin. Review how the wide camera is associated with the reconstructed path and how unconfirmed measurements persist across exposures. No time savings have been measured for this classifier.

The [split and replay report](../../docs/results/d1-original-harness/range-disagreement.json) includes all seed lists, input digests, eligible counts, flag counts and distinct windows. Seed 61583 was used for diagnosis only. Seed 11003 was used to compare classifiers and is independent of fitting. The separate 363017 section provided a check after selection. For a local archive root and an output directory separate from every driving checkpoint, run the following commands with the repository root and `training/d1` on `PYTHONPATH`.

```sh
python training/d1/fit_range_disagreement.py train "$ROOT" "$OUT"
node scripts/nike-commute/reconstruction-reference.mjs "$LOG" --traffic-motion | gzip > poses.gz
python training/d1/fit_range_disagreement.py inspect "$OUT" "$LOG" poses.gz --events flags.csv
```

### R854 · Why dropping unmatched wide detections fails

Every R853 flag during braking where front-wide alone supplied the closest range lacked a wide camera track ID. There were 30 on 11003 and 27 on R850. But among all eligible braking samples of that type without a track ID, 15 of 58 on 11003 and 7 of 46 on R850 actually had a body within 20 m during the preview. Dropping unassociated detections would discard genuine obstacles.

All 13 and 24 flagged retained readings respectively occurred within 0.6 s of a live range. In 10 and 16 cases respectively the last shortest range came from front-main alone. Reducing a two-second retention timeout to one second would miss every flagged retained reading. The relevant failure is in the first three updates after the source drops out.

For each eligible proceed and brake sample, trace the latest nonempty vision rangeSources back to its minimum, preserving ties. A missing track ID refers to wideLead on the source exposure. The [sourceHistory results](../../docs/results/d1-original-harness/range-disagreement.json) give lag in 0.2 s control steps. The close field counts a swept distance of 20 m or less at any of six exposures over one second. Counts are observations, not independent events.
