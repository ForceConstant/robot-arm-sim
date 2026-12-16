# Task 59 — Calibrate Aim Point: laser error quantified and minimized (2026-12-16)

Laser pointer sits in the closed jaws (no jaw command was sent all session; the
measured gripper stayed at 39.1 deg, drift < 0.05 deg over each leg).

## Measurement method

- Empty square **d5**, the same square as the first laser test (marker 22).
- `/aim-point` gives the calculated aim point (`aim_pixel` is in the rectified
  wrist frame, the same frame the overlay draws in).
- The red laser spot is detected in the *rectified* frame (the sweep harness
  originally ran detection on the raw bridge JPEG; corrected here):
  mask `(R-G)>45 & G<150` plus a blue>green term; neighbouring lobes within
  55 px are merged into one spot (the spot is a streak of 1-3 lobes, 20-40 px
  long), centroid is the spot position.
- Board millimetres of the spot: homography from the printed marker corners of
  the same frame (`charuco_face.corners_mm`), independent of FK, the camera
  mount and the board placement.
- `error = aim_pixel board position - laser spot board position` (board mm).

## Before the calibration (10 laser observations, two sweeps)

First sweep (d5, tip heights 22.0-83.7 mm):

| tip z mm | readout board source | aim - laser | mm |
|---|---|---|---|
| 83.7 | marker_solve | (-4.10, +11.00) | 11.74 |
| 74.0 | marker_solve | (-3.98, +11.21) | 11.90 |
| 64.6 | marker_solve | (-2.74, +11.12) | 11.45 |
| 54.6 | marker_solve | (-2.43, +12.29) | 12.53 |
| 44.6 | board_file | (-4.49, +15.34) | 15.99 |
| 34.6 | board_file | (-2.78, +4.70) | 5.46 |
| 27.5 | board_file | (-2.94, +7.48) | 8.03 |
| 22.0 | board_file | (-2.39, +4.34) | 4.96 |

Repeat sweep (same square, tip drifted in y between 14 and 37 mm because the
rel-dz legs do not hold xy): 12.45 (z59.7), 6.56 (44.4), 8.27 (30.5), 5.88
(23.7), 6.86 (21.9), 7.90 (40.9), 8.92 (50.7), 10.15 (61.7).

At <3 markers the readout fell back to `board_file:board.json` (or a stale
`plane_memory` authority pose); using a same-frame 2-marker plane would have
cut z45 from 15.99 to 12.21 mm and z28 from 8.03 to 4.57 mm.

## Where the error comes from

Fit one fixed line in the camera frame (4 dof: 2 lateral, 2 direction) so that
it meets every measured board plane at the laser dot - i.e. the laser's actual
beam line:

- before fit: perpendicular distance from the laser hit point to the modelled
  tool axis **4.9-12.4 mm** (RMS 10.1 mm);
- after fit: **0.6-2.6 mm** (RMS 1.82 mm);
- in the board plane: **0.6-2.6 mm** everywhere, leave-one-out 0.7-3.4 mm.

The fitted line expressed in the FK tool frame (`pose = kinematics.fk(joints)`):

- origin **(-12.69, -2.19, 0.00) mm**, direction **(0.11981, 0.04612, -0.99172)**;
- it is tilted **7.4 deg** from the jaw axis and crosses the tool z axis at
  z = -105 mm (the jaw tip depth is -110.45 mm), i.e. it passes through the
  jaw tip but at an angle, consistent with a laser seated inside the jaws.

This is the total aim offset (camera-mount/hand-eye residual + laser seating);
a single static ray explains all 10 observations to ~2 mm.

## Applied

- `live/aim_ray.json` = the fitted ray (tool frame).
- `live/aim.py`: `aim_ray_base(pose, ray)` + optional `ray=` on
  `evaluate_frame`; `aim_ray` field in the readout (`calibrated` vs
  `tool_axis`). Absent file = previous behaviour.
- `live/app.py`: load `aim_ray_file` (default `live/aim_ray.json`), pass the ray
  to the aim readout and to the aim_point move-mode direction.
- Aim tests: 16 passed (`test_aim_geometry`, `test_aim_pixel_validity`),
  `test_look_at_aim` 4 passed.
- robot-live restarted, `/aim-point` reports `"aim_ray": "calibrated"`.

## After the calibration (re-measured, `/aim-point` live)

| tip z mm | aim - laser | mm |
|---|---|---|
| 98.8 (home) | (-1.00, +2.82) | 3.00 |
| 59.5 | (+0.57, +1.01) | 1.16 |
| 44.2 | (+2.09, +4.30) | 4.78 |
| 34.6 | (+3.98, +1.88) | 4.40 |
| 27.5 | (+1.34, -0.84) | 1.58 |
| 22.0 (grasp height) | (+0.81, +0.20) | **0.83** |

Across the measured heights the error is now 0.8-4.8 mm (median ~1.6), against
4.9-16.0 mm before; **at grasp height (22 mm) it is 0.8 mm** (was 5.0-6.9 mm).

## Caveats

- The laser spot is a streak that is 20-40 px (~4-8 mm) long and splits into
  two lobes at some heights; its centroid carries ~1-2 mm of definition error
  (the residual after the fit is of that order).
- The calibration is only as good as the laser as a reference: the fitted
  beam is 7.4 deg off the jaw axis, so if the pointer is repositioned or
  removed the ray must be re-fitted (delete `live/aim_ray.json` to revert).
- At 1-2 markers the aim still uses the carried authority/board file plane;
  the residual 4.4-4.8 mm at z35-45 is probably that plane mismatch, not the ray.
