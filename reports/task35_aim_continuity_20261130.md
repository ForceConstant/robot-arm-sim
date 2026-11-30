# Task 35 -- aim continuity and one board-pose authority (simulation, measured lens)

Run 2026-11-30T16:55:34-0500. Square `e4`, centre `[14.0, -14.0]` mm, +/-14 mm box.
Heights 120 -> 10 mm tip, 12 steps.

## The authority

**The camera-derived pose is authoritative**; `live/board.json` is a boot seed
only. Aim, overlay grid/square, lattice and tip conversion all read
`BoardAuthority.pose()`, and every readout names `frame`, `frame_source`,
`frame_age_s`. The seed is readable only before the first measurement
(`SilentSubstitutionError` after), a second authority cannot be bound
(`SecondAuthorityError`), and a pose from another authority is refused
(`ForeignPoseError`).

This run seeds the board at `[12.0, -13.0, 0.0]` mm / 2.0 deg
from the physical mat -- **17.74 mm at the square centre**,
the size of the model-vs-camera gap #34 measured (17-22 mm).

## Lens and mount

- fovy **32.1445 deg**, render focal **833.01 px**,
  solver fy **833.014 px** (`[831.897, 833.014, 320.0, 240.0]`).
- Mount: **committed reference mount (validated baseline); lens narrowed by ROBOT_WRIST_FOVY**. The simulated camera is
  `32.1445 deg` fovy, and the mount the render
  uses is measured once from the model and used for every FK lift, so the marker
  solve and the aim share it.
- Mount vs the live calibration's `camera_in_tool`:
  **80.80 mm /
  162.90 deg**. That is a
  sim-vs-calibration mount gap, not a lens gap; recorded for #29, no calibration
  value changed.
- Identified chain-vs-scene arm-base gap: **[-0.0, 5.0, 0.0] mm**
  (a scene/chain reconciliation, recorded for #29; it is applied to *both* paths).

## Per-height aim (closed loop, both paths)

### Before -- marker plane + board.json frame

| z tip (mm) | markers | target | aim err phys (mm) | aim err model (mm) | overlay px | source |
|---|---|---|---|---|---|---|
| 120 | 7 | yes | 34.63 | 0.10 | - | plane:markers |
| 110 | 7 | yes | 34.42 | 0.00 | - | plane:markers |
| 100 | 6 | yes | 34.08 | 0.00 | - | plane:markers |
| 90 | 6 | yes | 33.74 | 0.00 | - | plane:markers |
| 80 | 4 | yes | 27.23 | 0.10 | - | plane:markers |
| 70 | 6 | yes | 25.56 | 0.00 | - | plane:markers |
| 60 | 6 | yes | 21.70 | 0.00 | - | plane:markers |
| 50 | 3 | yes | 20.87 | 0.00 | - | plane:markers |
| 40 | 3 | yes | 18.42 | 0.10 | - | plane:markers |
| 30 | 1 | NO | 25.30 | 17.49 | - | plane:markers |
| 20 | 1 | NO | 25.40 | 17.57 | - | plane:markers |
| 10 | 1 | NO | 25.40 | 17.65 | - | plane:markers |

- physical aim error: **median 25.48 mm, max 34.63 mm**
- model (board-frame) aim error: median 0.05 mm, max 17.65 mm
- target coverage: **9/12**, missing z = [30.0, 20.0, 10.0]

### After -- single authority

| z tip (mm) | markers | target | aim err phys (mm) | aim err model (mm) | overlay px | source |
|---|---|---|---|---|---|---|
| 120 | 9 | yes | 0.19 | 0.02 | 0.08 | markers |
| 110 | 9 | yes | 0.16 | 0.02 | 0.11 | markers |
| 100 | 9 | yes | 0.19 | 0.02 | 0.08 | markers |
| 90 | 8 | yes | 0.15 | 0.05 | 0.22 | markers |
| 80 | 6 | yes | 0.49 | 0.02 | 0.10 | markers |
| 70 | 4 | yes | 0.43 | 0.02 | 0.10 | markers |
| 60 | 2 | yes | 0.18 | 0.06 | 0.28 | markers |
| 50 | 2 | yes | 0.24 | 0.02 | 0.12 | markers |
| 40 | 2 | yes | 0.21 | 0.01 | 0.04 | markers |
| 30 | 1 | yes | 0.28 | 0.04 | 0.21 | markers_one |
| 20 | 1 | yes | 0.21 | 0.05 | 0.33 | markers_one |
| 10 | 1 | yes | 0.18 | 0.03 | 0.19 | markers_one |

- physical aim error: **median 0.2 mm, max 0.49 mm**
- model (board-frame) aim error: median 0.02 mm, max 0.06 mm
- target coverage: **12/12**, missing z = []
- overlay (aim marker vs projected square centre): **median 0.11 px,
  max 0.33 px**

## Held aim (#34 shape: correct at 120 mm, descend, do not re-aim)

- before: **median 20.26 mm, max 26.73 mm**,
  coverage 11/12
- after: **median 5.37 mm, max 5.68 mm**,
  coverage 12/12

## Pre-declared gates (sim, measured lens)

| gate | target | measured | verdict |
|---|---|---|---|
| aim error, every height | median <= 2.0 mm, max <= 3.0 mm | median 0.2 mm, max 0.49 mm | PASS |
| target existence | 100% of height steps | 12/12 | PASS |
| overlay agreement | <= 5 px every step | median 0.11 px, max 0.33 px | PASS |
| single authority | second source impossible; regression fails loudly | `tests/test_board_authority.py` 10 passed | PASS |
| readout names frame/source/age | every row | `frame`, `frame_source`, `frame_age_s` on every step | PASS |

## Branch disambiguation

One-marker frames use IPPE on the four marker corners; the two-fold branch is
resolved by, in order: camera above the board, board plane level (<20 deg), board
height near the seed, then pose continuity (<80 mm, <15 deg). Two surviving
branches with a near-tie residual are **refused and named**, never guessed.
Covered by `tests/test_board_authority.py`.

## What still degrades

- Plane memory is exact for a static board (the FK ray is live); the
  8 s bound exists to catch an undetected board move, after which the
  pose is flagged `stale`, not silently kept.
- The open calibration question is the **lens**: profile 47 deg, bench
  calibration 32.14 deg (f 833), sim-vs-IRL fit 35.70 deg. A wrong focal makes
  the marker range wrong by the same ratio and the aim drift with standoff -- a
  #29 item, not fixable from one frame.
- The scene `arm_gap` vs the calibration chain base differs by
  5.00 mm in y; reconciled here with a declared constant.

## Recorded for #29 (calibration questions, not changed here)

- **Lens.** `rig_profile/static.json` says `capture.fovy_deg` 47.0 (f 551.96);
  the bench calibration says 32.14 deg (f 831.9/833.0); `sim_vs_irl_fovfit`
  says 35.6995 deg (f 745.3). If the physical lens is 35.7 deg, a 32.14 deg
  solve overestimates range by ~12 % and the aim drifts with standoff -- the
  signature #34 measured. One frame cannot fix a wrong focal; the three values
  must be reconciled on the bench.
- **Arm base.** The scene's `BoardConfig.arm_gap` puts the arm base 5.00 mm
  (world +y) from the calibration chain's base (`so101:base` link at y -0.217 m
  vs the scene's -0.212 m). This run applies a declared one-time base alignment
  to both paths; the scene and the chain should be reconciled so no constant is
  needed.
- **board.json z.** `live/board.json` z is 423.77 mm while `live_config.json`
  `board_z_m` is 431.35 mm (7.58 mm apart). The file wins today; one of them is
  wrong.

## GIF

- orientation: **raw sensor landscape**, the same presentation as the validated
  stage 3/4/5 films. No rotation is applied; points are drawn on the frame the
  detector solves on.
- {"path": "/home/brian/robot-arm-sim/reports/task35_aim_continuity_20261130.gif", "frames": 13, "width": 1200, "height": 1043, "bytes": 3084692}
