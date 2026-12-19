# Story — Dual finger-laser aim point (test and calibration fingers)

Date: 2026-12-19 (Brian). Status: **step 1 implemented** (detect both spots and
their midpoint); remaining steps listed below.

## User story

**As** the robot-arm operator/calibrator,
**I want** the two red laser spots from the test fingers detected in the wrist
camera frame and their midpoint taken as the real aim point,
**so that** I can verify and calibrate the aim point against the physical tool
axis without the old single laser inside closed jaws and without trusting the
stored aim ray.

## Background

- Brian's 2026-12-19 physical change: each test finger now carries a laser
  pointing straight out along the finger.
- Both spots lie on the board on opposite sides of the tool axis; **the midpoint
  is the real aim point**, independent of jaw opening.
- The lasers are **test/calibration only**. The tactical/production fingers do
  not have them; no grasp, control or runtime path may require a laser.

## Scope

**In scope (this story)**

1. Detect two laser clusters in one wrist-camera RGB frame and return both
   centroids and their midpoint in pixels.
2. A test-only simulation mode (`AppearanceConfig.finger_lasers`, default
   `False`) that renders the two board spots for qualification.
3. Report the detected midpoint against the projected tool axis and the
   simulated spot positions; save an annotated image and JSON evidence.

**Out of scope**

- Changing the runtime aim ray (`live/aim_ray.json`) or the ordinary aim-point
  readout / grasp path.
- Any tactical/production finger hardware.
- Using oracle simulator state in the detector: detection is pure image
  processing; simulator truth is used only to score the demo.

## Acceptance criteria — step 1 (this delivery)

- [x] `chess_sim.laser_detect.detect_dual_lasers(rgb)` returns `ok=True`, two
      spot centroids and a midpoint for a frame with exactly two red clusters.
- [x] It rejects 0, 1 or 3+ comparable clusters with `ok=False` and no
      midpoint.  Smaller warm-background clusters (< 1/4 of the smaller laser
      spot) are ignored; the rule is stated in `laser_detect.py`.
- [x] Lobes of one spot within 55 px are merged; the cluster centroid is the
      plain mean of its mask pixels (same rule as the single-laser readout).
- [x] `AppearanceConfig().finger_lasers` is `False`; scene has no laser geoms
      unless the test flag is on.
- [x] On the recovery-pose wrist render (38 mm gap), the detected midpoint
      agrees with the projected tool axis and each spot with its emitter to
      ≤ 2 px.
- [x] `tools/dual_laser_detect.py` writes `annotated.png`, `wrist_raw.png` and
      `report.json` (run on the BC-250, never the Unraid host).

## Remaining steps (not done here)

1. Map the midpoint into board millimetres through a same-frame marker
   homography, and report the board-frame error (earlier task 59 rules apply:
   one board frame, fresh snapshot after settle, 1-marker views noted).
2. Calibrate/serve the midpoint: measure it over the reachable squares and
   heights (60/45/35/22.4 mm), compare with the calibrated `aim_ray` and the
   image-space aim servo; record the residuals.
3. Wire an opt-in live readout route (test flag only) and confirm with real
   test-finger frames; never enable it for tactical grasping.
4. Note the jaw opening used: with the jaws closed the two spots overlap and
   the detector must report one cluster (no midpoint), so calibration uses a
   declared open gap.

## Result (step 1 run, 2026-12-19, BC-250)

- Sim recovery pose, fingertip gap 38.0 mm, wrist camera 640x480; render ran on
  the BC-250 (`MUJOCO_GL=egl`).
- Detected spots: (269.3, 95.5) px area 386 and (366.0, 130.0) px area 351
  (two clusters, no dominance/ambiguity rejection).
- Detected midpoint: (317.64, 112.76) px.  Ground-truth spot midpoint
  (318.14, 112.76) px -> **0.49 px**; projected 3D tool-axis point on the board
  (318.88, 113.03) px -> **1.27 px**.
- Note the small difference between those two references: the midpoint of the
  two projected spot pixels is not identical to the projection of the 3D
  midpoint when the spots sit at different camera depths.  The board-mm
  midpoint via a same-frame homography is the calibration quantity (next step).
- Detector mask on all 10 task-59 live sweep frames: the added red-hue band
  kept 100% of the live mask pixels (hue 0-18 deg from red); sim wood is ~32 deg
  and is excluded.
- `tests/test_finger_lasers.py`: 9 passed on the BC-250.
- Evidence: `reports/dual_finger_lasers_20261219/{annotated.png,wrist_raw.png,report.json}`;
  attached to Chess Robot Arm #61.

## Where the code lives

- `chess_sim/finger_lasers.py` — test-only scene geometry and spot targets.
- `chess_sim/laser_detect.py` — two-spot detector and midpoint.
- `chess_sim/config.py` — `AppearanceConfig.finger_lasers` (default `False`).
- `tools/dual_laser_detect.py` — sim render + annotated evidence tool.
- `tests/test_finger_lasers.py` — detector and sim-render checks.
