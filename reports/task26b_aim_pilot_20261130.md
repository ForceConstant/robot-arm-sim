# Task 26b PILOT — aim-preserving poses on four #26 failure cases

Run 2026-11-30T14:08:43-0500 → 2026-11-30T14:11:39-0500.  Board pose in use (`live/board.json`): `{'x_mm': -11.5, 'y_mm': -37.72, 'z_mm': 423.77, 'yaw_deg': -165.5}`.

**Pilot only — four cases, not a sweep.** Measurement only: no deploy, no restart of `robot-live`, no change to `live/app.py`, no gripper, no push.

Method: pose each case with the **live aim path** (`POST /move {"mode":"aim_point"}`), i.e. translate the tool until the **tool axis** meets the board on the requested square, then measure five frames with the same Stage-4/5b lattice + marker pipeline #26 used. `h8@15` was additionally captured at the pre-aim tip-over-square pose (the #26 pose) on the same run.

## Camera health (start)
- frame 0: mean_gray **104.28**, markers [18, 19, 22, 23, 26, 27, 35]
- frame 1: mean_gray **104.18**, markers [18, 19, 22, 23, 26, 27, 35]
- frame 2: mean_gray **104.21**, markers [18, 19, 22, 23, 26, 27, 35]
- **PASS** — well above the mean<20 stop.

## Verdict per case (pre-declared pilot checks)

| case | lattice ≥4/5 | median \|Δ\| ≤2 mm | spread ≤1 mm | markers ≥3 (frac) | verdict |
|---|---|---|---|---|---|
| **h8@15** | 80% PASS | — mm (n=0) FAIL | 73.10 mm FAIL | 0% | FAIL |
| **h1@90** | 100% PASS | 9.89 mm (n=5) FAIL | 11.81 mm FAIL | 100% | FAIL |
| **a8@60** | 0% FAIL | — mm (n=0) FAIL | — mm FAIL | 0% | FAIL |
| **e4@15** | 0% FAIL | — mm (n=0) FAIL | — mm FAIL | 0% | FAIL |

**No case passes all three numeric checks.** The aim path did not rescue the failing cases; `a8` is unchanged and `e4@15` became *less* available than in #26 (4/5 → 0/5). `h1@90` improved but is still far outside the gate.

## Side-by-side: #26 (tip pose) vs #26b (aim pose)

| case | #26 avail | #26b avail | #26 med \|Δ\| | #26b med \|Δ\| | #26 spread | #26b spread | #26 markers ≥3 | #26b markers ≥3 |
|---|---|---|---|---|---|---|---|---|
| **h8@15** | 4/5 | 4/5 | — | — | 53.35 | 73.10 | 0/5 | 0/5 |
| **h1@90** | 5/5 | 5/5 | 13.90 | 9.89 | 20.53 | 11.81 | 0/5 | 5/5 |
| **a8@60** | 0/5 | 0/5 | — | — | — | — | 0/5 | 0/5 |
| **e4@15** | 4/5 | 0/5 | — | — | 1.10 | — | 0/5 | 0/5 |

### The aim leg itself (what the controller was asked to do)

| case | aim err at pose | aim err after | iters | stalled | AIM_PIXEL | aim ray length | tip moved by aim |
|---|---|---|---|---|---|---|---|
| **h8@15** | 6.49 mm | 0.86 mm | 3 | False | [275.11, 262.56] | 120.6 mm | 5.88 mm |
| **h1@90** | 3.86 mm | 4.72 mm | 2 | True | [144.28, 265.15] | 171.7 mm | 4.51 mm |
| **a8@60** | 4.27 mm | 0.81 mm | 3 | False | [210.63, 263.84] | 142.1 mm | 4.32 mm |
| **e4@15** | 6.46 mm | 3.93 mm | 4 | True | [329.01, 261.5] | 106.4 mm | 3.07 mm |

`stalled` = the app's own guard: two steps without a 10% error gain, i.e. the command was inside the servos' 3–4° directional deadband. That is why the h1 and e4 legs end with a 3.9–4.7 mm residual error while h8 and a8 converge below 1 mm: the requested correction was either big enough to move the servos or not.

p95 and max of |lattice − marker| where both exist (camera height above the printed plane, the same quantity for both estimators):

| case | #26 n | #26 p95 | #26 max | #26b n | #26b p95 | #26b max |
|---|---|---|---|---|---|---|
| **h8@15** | 0 | — | — | 0 | — | — |
| **h1@90** | 5 | 15.04 | 15.32 | 5 | 12.84 | 12.94 |
| **a8@60** | 0 | — | — | 0 | — | — |
| **e4@15** | 0 | — | — | 0 | — | — |

### h8@15, measured A/B on the same run (old pose vs aim pose)

| pose | lattice | per-frame lattice tip-mm values | spread | markers |
|---|---|---|---|---|
| old: tip over square (the #26 pose) | 1/5 | [166.3] → n/a (tip mm) | — | [0, 0, 0, 0, 0] |
| aim: tool axis on h8 | 4/5 | [169.7, 225.6, 153.0, 152.5] → n/a (tip mm) | 73.10 | [0, 0, 0, 0, 0] |

Both poses are in the same failure mode: the lattice either rejects (`non_orthogonal_pair`) or latches a far plane (~250–320 mm recovered for a ~110 mm camera standoff), which is the *wrong branch*. Aiming the tool axis moved the wrist by only 5.88 mm and changed nothing about the geometry the fit depends on.

## Motion integrity

- Executed legs: 11; **faults: 0**; HTTP 4xx/409 on a leg: 0.
- Wrist-branch flips refused by the gate: 0. Every leg was dry-run and its target roll printed before it moved.
- Roll: the configured HOME pose sets `wrist_roll` 22.4°, so homing moves roll from the standing 0.18° to 22.15° (a ~22° within-branch shift, same as #26). One transit (lift h8→60) was *solved* at roll 0.00 and executed to −0.18°, i.e. back to the 0.09° family: predicted by its own dry run and gated as within-branch (≤45°). No ±90/180 flip occurred.
- Home before and after (both returned `inside_zone: true`, roll 22.4°). No gripper command was sent at any point.

## What the aim path actually does (the finding)

`aim_point` is a **pure translation**: it moves the tool until the tool axis hits the square, holding the orientation. The jaw tip lies *on* that axis (`TIP_GRIPPER = (0,0,-0.1106)`), so for a near-vertical tool the aim pose is the tip pose plus a few millimetres. Measured tip displacement, old pose → aim pose: h8@15 5.88 mm, h1@90 4.51 mm, a8@60 4.32 mm, e4@15 3.07 mm.

The camera is not on that axis: its mount is `position = (63.6, 11.1, −13.2) mm` in the tool frame with a view axis ~34° off the tool axis (calibration `handeye-2026-11-18T11-block4c`). So aiming the tool does not aim the camera; it aims the gripper. At 15 mm tip height the camera sits ~112 mm above the board, where a 36° vertical FOV spans ~73 mm high by ~97 mm wide — about 2.6 x 3.5 squares. That is the binding constraint at low height: field of view, not aim. No translation of the tool adds field of view.

At the corners (`a8`, `h8`) the plane fit still fails on `non_orthogonal_pair` or latches a far branch: with the target square at the board edge only ~9–12 % of the *board* falls inside the frame (offline pre-check at the planned poses, from the calibrated mount), so the two line families have no support on both sides to constrain the vanishing points — unchanged by a 0.2–4 mm translation.

`e4@15` got **worse** (4/5 → 0/5, `homography only 4 inliers` / `lattice too small: 4 intersections`): the 6.5 mm aim correction re-centred the ~73 x 97 mm patch on e4 and left only 4 usable intersections, one short of the estimator's minimum of 6. At 15 mm the estimator is on a knife edge; small pose changes decide it either way.

`h1@90` is the one case where the aim pose measurably helped: markers in view went from 2/2/2/2/2 (#26) to 5/5/4/4/4, and the spread halved 20.53 → 11.807 mm, with median |Δ| 13.9 → 9.90 mm. Still 5× outside the 1.0 mm repeatability gate, because the lattice is extrapolating over 30–40 % board coverage with the gripper in frame.

## One correction to the brief

The brief says the central 15 mm case had "no answer at all" and "0 at 15 mm central". The #26 receipt actually records **e4@15 = 4/5 lattice** (one frame rejected, `lattice too small: 4 intersections (<6)`), with **zero marker agreement** because only 1 tag was visible (a marker solve needs 2). So the central 15 mm case had a lattice answer but no *checkable* answer. This pilot reproduces the marker blindness (1 tag, n=0) and, on the aim pose, loses the lattice estimate too.

## Reading the numbers honestly

- Every |Δ| here is lattice-vs-marker agreement on the *same frames*, not an absolute height check — there is still no independent datum.
- A case with no marker solve (needs ≥2 ids) has no |Δ| at all; that is reported as n=0 rather than as agreement.
- The `non_orthogonal_pair` and far-branch frames are counted as *unavailable*, never averaged in.

## Files

- `tools/task26b_aim_pilot.py` (47598 bytes)
- `reports/task26b_aim_pilot_20261130.json` (84250 bytes)
- `reports/task26b_aim_pilot_20261130.md` (8215 bytes)
- `reports/task26b_aim_pilot.png` (909426 bytes)
- `reports/task26b_aim_pilot.gif` (409703 bytes)

*Raw and annotated frames: `reports/task26b_aim_pilot_frames/` (on disk, not committed). No Stage 3/4/5/5b, #25, #26, #27 or #32 receipt was modified. Committed locally, not pushed.*
