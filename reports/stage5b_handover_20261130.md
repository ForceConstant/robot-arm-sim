# Stage 5b - handover-height descent (2026-11-30)

Brian:

> "at height we don't really need to know how high we are to any accuracy, it is
> only when we get close to pieces and have to know when we are just above the
> pieces, and then when we lower to grasping height."

Simulation only, BC-250 (CachyOS), tree at `6cd9a2e` - task27: fix the report table separator.  No arm motion outside the simulator, no gripper, no `/move`, no `/scan`, no deploy.

* scene `full` (32 pieces), squares h8, g8, a1, b2, d4, e4
* blind phase: 113.3 mm tip down to the handover, commanded increments <= 8 mm, **no estimate consumed**
* measured phase: at/below the handover, increments <= 6 mm, stop when the estimate says pickup height
* handovers run: tip 60 mm, tip 35 mm
* reuse: stage5_descent_tracking._measure + stage5 metrology + stage5_descent_tracking_common.stop_rule - the metrology, the stop rule and the scene are Stage 5's; only the descent policy is new

## What changed against Stage 5, and why

Stage 5 measured every step from the top and had one failure: `a1` aborted at
step 2 (197 mm camera height) because the estimate rose 6.75 mm while the tip
fell 5.97 mm - three lines per family, homography RMS 0.088 px, no redundancy.
Below 180 mm that same square is inside 0.55 mm at every step.  The estimate was
not untrustworthy everywhere; it was untrustworthy *high up*, and Stage 5 had no
way to say so because it consulted it from the first frame.

Stage 5b declares a handover height.  Above it the arm steps down open loop in
bounded commanded increments and the policy is never handed a number - not
filtered, not down-weighted, never offered.  The refusal is structural:
`HandoverDescent.observe` raises if a numeric estimate reaches it in the blind
phase, and every estimate that *is* consumed is logged with the command height
that consumed it (`policy_audit.consumed`).  Gate 3 reads that record.

## Environment check before the tables

Every height below is a simulator truth, but the poses are only the ones
Stage 5 validated if this tree still renders the same arm and the same wrist
camera.  Both are checked, from numbers rather than from the banner.

| quantity | Stage 5 receipt | this run | delta |
| --- | --- | --- | --- |
| home-pose tip (mm) | 261.239 | 261.239 | +0.000 |
| home-pose camera (mm) | 265.649 | 265.649 | +0.000 |
| parked tip (mm) | 84.533 | 84.533 | +0.000 |
| sim-vs-calibration mount gap (mm) | 158.745 | 158.745 | +0.000 |

Reproduced: Stage 5's receipt was produced at `5df3555`, and this tree renders the same
arm and wrist camera within 0.2 mm.  The six squares are the same six poses.

Wrist camera: tool `cad_parallel`, resolved fovy 47.0000 deg -> f 552.0 px against the
metrology's f 552.0 px (ratio 1.0000, match).  This is the check that
caught the stock-tool fallback: with `ROBOT_GRIPPER` unset the sim renders the
stock gripper at fovy 36 deg (f 739 px) while the metrology assumes the
reference lens at f 552 px, and every height reads ~25 % low - confidently and
without an error.  The tool is run with
`ROBOT_GRIPPER=cad_parallel` so the two agree.

## Gates (declared before the run)

* **G1 landing** - final true tip within +/-1.5 mm on 6 of 6, none worse than 3.0 mm
* **G2 aborts** - zero aborts other than a named detector failure; each named with step and reason
* **G3 no trust above handover** - no grid estimate consumed above the declared handover; machine-checked from the record (est_consumed rows), not asserted
* **G4 blind drift** - report achieved-vs-commanded drift for every blind leg (max and p95) under the #27 accounting
* **G5 no under drive** - nothing commanded below target by more than 2.0 mm

| gate | handover tip 60 mm | handover tip 35 mm |
| --- | --- | --- |
| G1 landing | PASS - 6/6 within +/-1.5 mm, worst 0.60 mm | PASS - 6/6 within +/-1.5 mm, worst 0.41 mm |
| G2 aborts | PASS - 0 aborts (0 unnamed); no aborts | PASS - 0 aborts (0 unnamed); no aborts |
| G3 no trust above handover | PASS - 0 estimates consumed above 60 mm; 53 consumed at/below it; 42 measured above and refused (max cmd 113.3 mm) | PASS - 0 estimates consumed above 35 mm; 29 consumed at/below it; 60 measured above and refused (max cmd 113.3 mm) |
| G4 blind-phase drift | REPORT - 36 blind legs: max 3.73 mm, p95 1.85 mm, 3 below min_dz_frac 0.90 | REPORT - 54 blind legs: max 3.73 mm, p95 1.05 mm, 3 below min_dz_frac 0.90 |
| G5 no under-drive | PASS - max 0.00 mm below target (allowed 2.0) | PASS - max 0.00 mm below target (allowed 2.0) |
| overall | **PASS** | **PASS** |

G4 is a report, not a pass/fail: the brief asks for the number, and in
simulation a perfect servo makes it zero except where IK itself misses.

## Handover tip 60 mm (camera ~147 mm)

### Landing, per square

| square | piece | target mm | blind legs | measured legs | retries | top IK err | final IK err | TRUE landing | landing error | stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| h8 | r | 10.6 | 7 | 9 | 0 | 0.64 | 0.96 | 11.20 | +0.60 | estimated_at_or_below_target |
| g8 | n | 18.5 | 7 | 8 | 0 | 14.40 | 0.92 | 18.19 | -0.31 | estimated_at_or_below_target |
| a1 | r | 10.6 | 7 | 10 | 0 | 0.54 | 0.50 | 10.69 | +0.09 | target_command_reached_estimate_disagrees |
| b2 | p | 22.4 | 7 | 8 | 0 | 0.30 | 0.36 | 22.36 | -0.04 | estimated_at_or_below_target |
| d4 | empty | 16.0 | 7 | 9 | 0 | 0.08 | 0.20 | 16.10 | +0.10 | target_command_reached_estimate_disagrees |
| e4 | empty | 16.0 | 7 | 9 | 0 | 0.08 | 0.20 | 16.10 | +0.10 | target_command_reached_estimate_disagrees |

### Proof that nothing was consumed above the handover (machine-checked)

| square | blind legs | estimates measured above & refused | highest cmd that consumed an estimate | lowest | consumed count | > handover? |
| --- | --- | --- | --- | --- | --- | --- |
| h8 | 7 | 7 | 60.0 | 12.0 | 9 | 0 |
| g8 | 7 | 7 | 60.0 | 18.5 | 8 | 0 |
| a1 | 7 | 7 | 60.0 | 10.6 | 10 | 0 |
| b2 | 7 | 7 | 60.0 | 22.4 | 8 | 0 |
| d4 | 7 | 7 | 60.0 | 16.0 | 9 | 0 |
| e4 | 7 | 7 | 60.0 | 16.0 | 9 | 0 |

Every row of the record with `est_consumed: true` was checked: **0 of 53** consumed estimates sit above 60 mm.  Above the handover the metrology still ran - it has to, the frames carry the lattice overlay and the GIF's shadow curve - and it was refused 42 times, so this is "estimates existed and were not used", not "there were no estimates".

### Blind phase - achieved vs commanded (#27 accounting)

36 blind legs, tolerance 50 % of the commanded step, `min_dz_frac` 0.90.

| statistic | achieved-vs-commanded error (mm) |
| --- | --- |
| p50 | 0.14 |
| p95 | 1.85 |
| max | 3.73 |
| legs outside tolerance | 0 |
| legs below min_dz_frac | 3 |

Legs the rig's `min_dz_frac` rule would refuse:

| square | step | from cmd | to cmd | achieved fraction |
| --- | --- | --- | --- | --- |
| g8 | 1 | 113.3 | 105.3 | 0.534 |
| g8 | 2 | 105.3 | 97.3 | 0.598 |
| g8 | 3 | 97.3 | 89.3 | 0.824 |

(In the simulator the servo is perfect, so any drift here is IK saturation,
not servo error.  On the rig this is the number that catches a short leg.)

Open-loop offset when measurement starts (true tip minus the handover command):

| square | at cmd | TRUE | offset mm |
| --- | --- | --- | --- |
| h8 | 60.0 | 60.0 | -0.01 |
| g8 | 60.0 | 60.0 | +0.00 |
| a1 | 60.0 | 59.8 | -0.23 |
| b2 | 60.0 | 59.9 | -0.07 |
| d4 | 60.0 | 60.3 | +0.30 |
| e4 | 60.0 | 60.3 | +0.30 |

## Handover tip 35 mm (camera ~122 mm)

### Landing, per square

| square | piece | target mm | blind legs | measured legs | retries | top IK err | final IK err | TRUE landing | landing error | stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| h8 | r | 10.6 | 10 | 5 | 0 | 0.64 | 0.96 | 10.19 | -0.41 | estimated_at_or_below_target |
| g8 | n | 18.5 | 10 | 4 | 0 | 14.40 | 0.92 | 18.19 | -0.31 | estimated_at_or_below_target |
| a1 | r | 10.6 | 10 | 6 | 0 | 0.54 | 0.50 | 10.69 | +0.09 | target_command_reached_estimate_disagrees |
| b2 | p | 22.4 | 10 | 4 | 0 | 0.30 | 0.36 | 22.36 | -0.04 | estimated_at_or_below_target |
| d4 | empty | 16.0 | 10 | 5 | 0 | 0.08 | 0.20 | 16.10 | +0.10 | target_command_reached_estimate_disagrees |
| e4 | empty | 16.0 | 10 | 5 | 0 | 0.08 | 0.20 | 16.10 | +0.10 | target_command_reached_estimate_disagrees |

### Proof that nothing was consumed above the handover (machine-checked)

| square | blind legs | estimates measured above & refused | highest cmd that consumed an estimate | lowest | consumed count | > handover? |
| --- | --- | --- | --- | --- | --- | --- |
| h8 | 10 | 10 | 35.0 | 11.0 | 5 | 0 |
| g8 | 10 | 10 | 35.0 | 18.5 | 4 | 0 |
| a1 | 10 | 10 | 35.0 | 10.6 | 6 | 0 |
| b2 | 10 | 10 | 35.0 | 22.4 | 4 | 0 |
| d4 | 10 | 10 | 35.0 | 16.0 | 5 | 0 |
| e4 | 10 | 10 | 35.0 | 16.0 | 5 | 0 |

Every row of the record with `est_consumed: true` was checked: **0 of 29** consumed estimates sit above 35 mm.  Above the handover the metrology still ran - it has to, the frames carry the lattice overlay and the GIF's shadow curve - and it was refused 60 times, so this is "estimates existed and were not used", not "there were no estimates".

### Blind phase - achieved vs commanded (#27 accounting)

54 blind legs, tolerance 50 % of the commanded step, `min_dz_frac` 0.90.

| statistic | achieved-vs-commanded error (mm) |
| --- | --- |
| p50 | 0.07 |
| p95 | 1.05 |
| max | 3.73 |
| legs outside tolerance | 0 |
| legs below min_dz_frac | 3 |

Legs the rig's `min_dz_frac` rule would refuse:

| square | step | from cmd | to cmd | achieved fraction |
| --- | --- | --- | --- | --- |
| g8 | 1 | 113.3 | 105.3 | 0.534 |
| g8 | 2 | 105.3 | 97.3 | 0.598 |
| g8 | 3 | 97.3 | 89.3 | 0.824 |

(In the simulator the servo is perfect, so any drift here is IK saturation,
not servo error.  On the rig this is the number that catches a short leg.)

Open-loop offset when measurement starts (true tip minus the handover command):

| square | at cmd | TRUE | offset mm |
| --- | --- | --- | --- |
| h8 | 35.0 | 34.3 | -0.74 |
| g8 | 35.0 | 34.7 | -0.34 |
| a1 | 35.0 | 35.0 | -0.03 |
| b2 | 35.0 | 34.8 | -0.17 |
| d4 | 35.0 | 35.1 | +0.15 |
| e4 | 35.0 | 35.1 | +0.15 |

## Both handovers, side by side

| measure | tip 60 mm | tip 35 mm |
| --- | --- | --- |
| verdict | PASS | PASS |
| within +/-1.5 mm | 6/6 | 6/6 |
| worst landing (mm) | 0.60 | 0.41 |
| aborts | 0 | 0 |
| blind legs | 36 | 54 |
| blind drift p95 (mm) | 1.85 | 1.05 |
| blind drift max (mm) | 3.73 | 3.73 |
| blind legs below min_dz_frac | 3 | 3 |
| worst handover offset (mm) | 0.30 | 0.74 |
| measured legs (total) | 53 | 29 |
| renders (total) | 95 | 89 |

## Recommendation

**Default handover: tip 60 mm** (camera ~147 mm).

Decided by this rule, fixed before the run: *gate failure loses; then worst landing error at a 0.30 mm margin; then handover (open-loop) offset at a 0.30 mm margin; then fewer measured legs*.  Applied to the record: handover offset - open-loop offset at the handover 0.30 vs 0.74 mm (margin 0.44 mm).

At tip 60 mm the descent consumed 53 estimates, all at or below the handover, landed 6/6 squares within +/-1.5 mm with a worst case of 0.60 mm, and had 0 aborts.

The other setting (tip 35 mm) also passed every gate (6/6 within +/-1.5 mm, worst 0.41 mm, 0 aborts): the two are not far apart, and the choice is a margin,
not a rescue.  What separates them is what the blind phase costs.  Tip 35 mm travels 78 mm blind against 53 mm, so it arrives at the first measured frame with a larger open-loop offset (0.74 mm against 0.30 mm) - the quantity the #27 rule grades and
the only thing the handover cannot correct for free.  It does buy fewer measured legs (29 against 53), i.e. less time in the loop and fewer frames that can fail.
Its lower blind-drift p95 (1.05 against 1.85 mm) is a leg-count effect, not a robustness win: the maximum is the same 3.73 mm g8 IK-saturation leg in both.

Two cautions on that choice.  First, the landing difference between the settings (0.60 vs 0.41 mm) is below the pre-declared 0.30 mm margin, so it is a tie, not evidence.  Second, the tie is settled by the rule's order: had "fewer measured legs" come before the
open-loop offset, tip 35 mm would win instead.  The record does not force this
choice; it makes it small and states the number it turned on.

## What this does and does not show

* The blind phase is the same *measurement* as Stage 5's Phase A ladder - the
  frames are still measured, they are just not allowed to steer.  So the
  Stage 5 range table still describes this data: 120-150 mm camera height is
  the best band (p95 0.66 mm), 190-205 mm the worst (p95 4.37 mm, max 5.97).
  A handover at tip 60 mm puts the first measured frame at ~147 mm camera
  height, tip 35 mm at ~122 mm.
* A handover only buys freedom from a *bad* estimate; it cannot manufacture a
  good one.  If the lattice were biased low just below the handover, the loop
  would stop early and the landing error would show it - that is why G1 is
  scored on the true tip, not the estimate.
* Sim only: no servo error, no vibration, no cable drag.  The blind-phase
  drift table is therefore a demonstration of the accounting, not a
  measurement of the rig.

## Artifacts

* JSON `reports/stage5b_handover_20261130.json` - every leg, every square, both handovers
* plots `/home/brian/robot-arm-sim/reports/stage5b_handover_plots.png` ([530, 2580])
* GIF `/home/brian/robot-arm-sim/reports/stage5b_handover_ckpt1.gif` - 41 frames, 560x470, 13.66 s, 3045 KB, encoded from 37 frames (every 3 kept)

