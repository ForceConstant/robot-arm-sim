# Task 59 — final post-change aim-vs-laser sweep, d5 (2026-12-16)

Final code under test: calibrated aim ray (`aim_ray: "calibrated"`), same-frame
2-marker BoardPose readout, image-space cmd-point aim servo. Laser pointer in
closed jaws, no jaw/gripper command sent (gripper stayed **39.1 deg** on every
leg; drift < 0.01 deg).

## Method

- Empty square **d5** (centre -14, 14 mm). Arm went home, then `xyz` to d5 at
  z60, then `rel dz` legs down to tip z 45 / 35 / 28 / 22.4 mm. Every motion via
  `tools/task50_irl_20261208.py:move_leg` (dry-run + clearance + settle;
  `min_path_z` enforced). Home between/after.
- At each height: one rectified frame (undistorted bridge capture), marker
  detection (`chess_sim.fiducials.detect_markers`), homography H from the
  printed marker corners (`charuco_face` layout), red laser-streak centroid
  (merged lobes within 55 px, mask `(R-G)>45 & G<150` plus blue term), read
  `GET /aim-point` after a 0.7 s wait. Two measurements per height ~1 s apart.
- `aim_px -> board mm` and `laser_px -> board mm` both through the same-frame H;
  `error = aim - laser` in board mm.
- Output: `reports/task59_aim_final_sweep_20261216.json` (entries + legs) and
  `reports/task59_aim_final_sweep_20261216_frames/` (10 rectified frames).

## Official sweep (final code, 14:42–14:43 EST)

Marker count: 1 marker (`[22]`) in every frame of this sweep; the readout's
same-frame ≥2-marker solve was the 3-marker home view (`marker-solve`) carried
while only marker 22 was in view. `seed_source: marker_solve`, `aim_ray:
calibrated` in all 10 readings. Readout square: d5 in all 10.

| req z mm | tip z mm | m | sample | aim_pixel (px) | laser px (px) | aim_board_mm | err = aim−laser (mm) | \|err\| mm |
|---|---|---|---|---|---|---|---|---|
| 60.0 | 59.7 | 1 | 1 | (87.28, 288.64) | (88.0, 285.7) | (-19.3, 0.1) | (+0.55, -0.22) | 0.59 |
| 60.0 | 59.7 | 1 | 2 | (87.28, 288.64) | (88.4, 286.3) | (-19.3, 0.1) | (+0.42, -0.27) | 0.50 |
| 45.0 | 44.6 | 1 | 1 | (138.63, 287.08) | (121.7, 279.4) | (-18.1, 13.4) | (+1.83, +3.13) | 3.63 |
| 45.0 | 44.6 | 1 | 2 | (138.63, 287.08) | (122.4, 279.2) | (-18.1, 13.4) | (+1.85, +3.00) | 3.52 |
| 35.0 | 34.6 | 1 | 1 | (167.31, 286.21) | (159.4, 266.4) | (-18.0, 15.8) | (+3.64, +1.06) | 3.79 |
| 35.0 | 34.6 | 1 | 2 | (167.31, 286.21) | (160.7, 266.4) | (-18.0, 15.8) | (+3.61, +0.81) | 3.70 |
| 28.0 | 27.5 | 1 | 1 | (189.60, 285.54) | (197.3, 273.0) | (-17.7, 18.3) | (+1.91, -1.77) | 2.60 |
| 28.0 | 27.5 | 1 | 2 | (189.60, 285.54) | (199.9, 274.6) | (-17.7, 18.3) | (+1.58, -2.25) | 2.75 |
| 22.4 | 22.0 | 1 | 1 | (207.93, 284.98) | (216.6, 276.8) | (-17.6, 19.9) | (+1.11, -1.82) | 2.13 |
| 22.4 | 22.0 | 1 | 2 | (207.93, 284.98) | (216.8, 277.8) | (-17.6, 19.9) | (+0.94, -1.84) | 2.07 |

Pair repeatability at one pose: ≤0.1 mm (laser centroid jitter up to ~2.7 px,
~0.6 mm, between the two frames). No refusals; all clearances `violations 0`.
Tip xy drifted during the descent as before (y 14.1 → 18.3 mm over 37.7 mm).

## Repeat sweep — readout variance from the carried 2-marker BoardPose

A second full sweep (same script, same sequence) is in
`reports/task59_aim_final_sweep_20261216_run2.json` (+ `_run2_frames/`).
There, z60 saw **2 markers `[22, 27]`**, so the readout replaced the carried
3-marker home pose with a fresh **2-marker PnP** solve; every lower height
(1 marker `[22]`) then carried that plane:

| req z mm | tip z mm | m | aim_pixel | laser px | \|err\| mm (m1 / m2) |
|---|---|---|---|---|---|
| 60.0 | 59.3 | 2 | (103.06, 288.16) | (87.3, 284.3) | 3.26 / 2.96 |
| 45.0 | 44.6 | 1 | (102.92, 288.16) | (122.8, 289.4) | 3.82 / 3.86 |
| 35.0 | 35.3 | 1 | (126.09, 287.46) | (159.0, 301.1) | 6.61 / 6.14 |
| 28.0 | 28.0 | 1 | (146.06, 286.86) | (186.1, 304.7) | 7.98 / 8.11 |
| 22.4 | 22.1 | 1 | (163.15, 286.34) | (216.1, 295.0) | 9.91 / 10.48 |

Same `seed_source: marker_solve`, `aim_ray: calibrated`, gripper 39.1, no
refusals; pairs repeat to ≤0.6 mm. The 2-marker plane tilt is noisier, and the
error grows with descent (3 → 10.5 mm) because the 1-marker frames carry that
plane. A separate z60→z45 probe gave `aim_pixel` (114.9, 287.8) at z45 — a third
carried-plane realisation.

Root of the variance: `/aim-point` carries the last ≥2-marker BoardPose while
only 1 marker is in view, and `frame_age_s` freezes at the age of that carried
solve (0.44–0.60 s held constant across repeated reads), so waiting/reading
again does not refresh it. The result therefore depends on which frame last had
≥2 markers (3-marker home view: 0.5–3.8 mm; close-range 2-marker solve:
3–10.5 mm).

## Anomalies / refusals

- No motion refusals or jaw movement. All legs `violations 0`, z-hold ok.
- Preliminary sweep (14:33) had a missed red-spot detection at z35 sample 2;
  script now recaptures up to 3× on an empty detection (never happened again).
- Wrist roll stayed 0.18 deg throughout; arm ended at home (tip 16.9, -8.5,
  98.6), gripper 39.1, mode REMOTE, armed, no fault.
