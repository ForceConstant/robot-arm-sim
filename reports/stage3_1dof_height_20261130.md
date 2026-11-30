# Stage 3 — 1-DOF board height, simulation sweep (2026-11-30)

**Simulation only.** No physical arm motion, no gripper actuation, no `/move`, no `/scan`. Everything below was measured by posing the MuJoCo scene the rig is modelled on, rendering the wrist camera, and running detection on that render.

- Host: `cachyos-x8664` (CachyOS, BC-250), `4` workers, chunk 4
- Tree: `1e4e6abcfec87bf722dd7b704f2959e7b828ee26` — stage2: physical bounded handoff at fixed pose (empty jaws, 3/3 alignment; lift primitive droops)
- Receipt: `/home/brian/robot-arm-sim/reports/stage3_1dof_height_20261130.json`
- Frames: `reports/stage3_1dof_height_frames/` (one annotated PNG per square)
- Progress GIF: `reports/stage3_1dof_height_sweep.gif`

## What was being tested

The wrist camera is rigidly mounted to the tool and the board face is planar, so the tool's height above the board is one degree of freedom. The proposal: cache the board plane once at approach height (many markers in view), then during the descent measure height from whatever board points are still detectable, and use that instead of trusting FK — because the lift primitive was being graded against its own step size.

The question this sweep answers is narrow and empirical: **at the height where the jaws have to close, on a fully populated board, are there enough detectable board points to measure height to 1 mm?**

## Method

- **Scene `full`**: standard start position, 32 pieces on ranks 1/2/7/8 — the worst case Brian asked for. **Scene `empty`**: same squares, board cleared, so occlusion is isolated from view geometry.
- **23 target squares** spanning corners (a1 h1 a8 h8), edges (a4 h5 d1 e8), centre (d4 e4 d5 e5), occupied light squares carrying a marker under the piece (a2 b1 c2 d1 e2 f1), occupied dark squares with no marker underneath (b2 d2 f2) and knights (b1 g1 b8 g8).
- **Parity is computed, not assumed.** `a1` is dark and the printed markers sit in the *light* squares only, so a piece on a light square hides a marker and a piece on a dark square hides nothing. The brief's guess that `a2 c2 e2` were the occupied *black* squares is wrong — all three are light, i.e. they do carry markers — so the class is kept for them as `occupied_light` and true occupied-dark squares (`b2 d2 f2`) were added. The sweep refuses to start if a class label contradicts `H.parity`. Parity itself is pinned by `tests/test_stage3_1dof_height.py::test_square_parity_is_computed_not_assumed`.
- **Grasp height per square** from `docs/hardware.md` (pawn 22.4, rook 10.6, knight 18.5, bishop 20.2, queen 34.3, king 38.3 mm); empty squares use the 16 mm nominal. The arm was posed kinematically at that height and the *achieved* tip height used as ground truth, so an unreachable pose degrades the target, not the score.
- **Four estimators plus FK per frame:**
  - **A** full planar solve, ≥2 markers — `Board.solve`'s own gate and branch rule (both IPPE branches refined, lower residual wins)
  - **B** single-marker solve, 4 coplanar corners — the relaxed ≥1 gate
  - **C** ChArUco saddle corners only (`cv2.aruco.CharucoDetector`, `legacyPattern`)
  - **D** 1-DOF: plane pose cached at the approach frame, camera x/y held, orientation from telemetry, only the height re-solved from the points visible now
  - **D3** the same fit with x/y free again (≥2 points), as a control on whether it is the cached pose that carries the result
  - **FK** tip height from the commanded joints through the simulator's kinematics

Ground truth is the simulator: camera height above the printed face and the tip height at the posed joints. Height is scored as tip height, i.e. camera height minus the calibrated mount offset — the quantity the lift primitive is graded on.

## Pre-declared gates (written before the run, not moved afterwards)

| gate | requirement |
| --- | --- |
| height accuracy | p50 ≤ 1.0 mm, p95 ≤ 2.0 mm, max ≤ 3.0 mm vs sim ground truth |
| coverage | a height estimate at **every** target square (0 failures); a square that cannot produce one is named |
| minimum geometry | usable points reported per square; fewer than 4 is a hard failure of the corner-only premise |
| honesty | FK reported on the same squares and ground truth; say so if FK wins |

## Gate verdicts

| scene | method | n | p50 mm | p95 mm | max mm | height-accuracy gate | coverage |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| full | A | 10 | 0.26 | 4.45 | 7.23 | fail | fail |
| full | B | 16 | 0.61 | 8.11 | 22.16 | fail | fail |
| full | C | 0 | - | - | - | fail (no estimates) | fail |
| full | D | 18 | 2.19 | 194.81 | 295.10 | fail | fail |
| full | D3 | 18 | 5.88 | 183.68 | 295.10 | fail | fail |
| full | FK | 23 | 0.00 | 0.00 | 0.00 | pass | n/a |
| empty | A | 19 | 0.14 | 1.38 | 4.08 | fail | fail |
| empty | B | 22 | 0.45 | 0.73 | 1.31 | pass | fail |
| empty | C | 0 | - | - | - | fail (no estimates) | fail |
| empty | D | 22 | 1.26 | 4.26 | 5.51 | fail | fail |
| empty | D3 | 22 | 4.08 | 7.35 | 10.67 | fail | fail |
| empty | FK | 23 | 0.00 | 0.00 | 0.00 | pass | n/a |

- **Minimum geometry, `full`**: fail — 4 square(s) below 4 usable points: h1, a8, b2, g8 (minimum 0).
- **Minimum geometry, `empty`**: fail — 1 square(s) below 4 usable points: h8 (minimum 0).
- **FK vs the estimators, `full`**: FK was closer than 62 of the 62 vision estimates that were produced.
- **FK vs the estimators, `empty`**: FK was closer than 85 of the 85 vision estimates that were produced.

Plainly: **the gates fail.**

- Height accuracy: only **B on the empty board** passes (p50 0.45, p95 0.73, max 1.31 mm). Every other method/scene combination fails, including all four estimators on the fully populated board.
- Coverage: **no method covers all squares in either scene.** A is worst (13/20 failures on `full`).
- Minimum geometry: failed — squares with zero usable points exist on the full board.
- FK wins everywhere, by construction; see the honesty section.

## The number Brian asked about: points visible at grasp height

Fully populated board (32 pieces, standard start position), wrist frame at the piece's grasp height:

| square | classes | parity | piece | grasp mm | markers | ids | charuco | points |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| a1 | corner | dark | r | 10.6 | 1 | 17 | 0 | 4 |
| h1 | corner | light | r | 10.6 | 0 | — | 0 | 0 |
| a8 | corner | light | r | 10.6 | 0 | — | 0 | 0 |
| h8 | corner | dark | r | 10.6 | 1 | 17 | 0 | 4 |
| a4 | edge | light | — | 16.0 | 2 | 17,21 | 1 | 9 |
| h5 | edge | light | — | 16.0 | 2 | 20,24 | 1 | 9 |
| d1 | edge, occupied_light | light | q | 34.3 | 1 | 14 | 0 | 4 |
| e8 | edge | light | k | 38.3 | 1 | 26 | 0 | 4 |
| d4 | centre | dark | — | 16.0 | 2 | 18,19 | 0 | 8 |
| e4 | centre | light | — | 16.0 | 3 | 15,19,23 | 2 | 14 |
| d5 | centre | light | — | 16.0 | 3 | 19,22,27 | 2 | 14 |
| e5 | centre | dark | — | 16.0 | 2 | 22,23 | 0 | 8 |
| b1 | occupied_light, knight | light | n | 18.5 | 1 | 13 | 0 | 4 |
| f1 | occupied_light | light | b | 20.2 | 1 | 15 | 0 | 4 |
| a2 | occupied_light | light | p | 22.4 | 2 | 13,17 | 1 | 9 |
| c2 | occupied_light | light | p | 22.4 | 2 | 14,18 | 1 | 9 |
| e2 | occupied_light | light | p | 22.4 | 2 | 15,19 | 1 | 9 |
| b2 | occupied_dark | dark | p | 22.4 | 0 | — | 0 | 0 |
| d2 | occupied_dark | dark | p | 22.4 | 1 | 13 | 0 | 4 |
| f2 | occupied_dark | dark | p | 22.4 | 2 | 15,19 | 1 | 9 |
| g1 | knight | dark | n | 18.5 | 1 | 15 | 0 | 4 |
| b8 | knight | dark | n | 18.5 | 1 | 17 | 0 | 4 |
| g8 | knight | light | n | 18.5 | 0 | — | 0 | 0 |

- Zero markers: **4** squares (h1, a8, b2, g8).
- Exactly one marker: **9** squares (a1, h8, d1, e8, b1, f1, d2, g1, b8).
- Two or more markers (A's gate): **10** squares (a4, h5, d4, e4, d5, e5, a2, c2, e2, f2).
- ChArUco corners never exceeded 2 in any frame, so method C never had the 4 it needs.

Empty-board control, same squares:

| square | markers | ids | charuco | points |
| --- | ---: | --- | ---: | ---: |
| a1 | 1 | 5 | 0 | 4 |
| h1 | 1 | 8 | 0 | 4 |
| a8 | 1 | 33 | 0 | 4 |
| h8 | 0 | — | 0 | 0 |
| a4 | 2 | 17,21 | 1 | 9 |
| h5 | 2 | 20,24 | 1 | 9 |
| d1 | 3 | 6,11,14 | 2 | 14 |
| e8 | 2 | 31,35 | 1 | 9 |
| d4 | 2 | 18,19 | 0 | 8 |
| e4 | 4 | 11,15,19,23 | 3 | 19 |
| d5 | 4 | 19,22,27,30 | 3 | 19 |
| e5 | 2 | 22,23 | 0 | 8 |
| b1 | 3 | 5,10,13 | 1 | 13 |
| f1 | 2 | 7,12 | 1 | 9 |
| a2 | 2 | 9,13 | 1 | 9 |
| c2 | 4 | 6,10,14,18 | 3 | 19 |
| e2 | 3 | 7,11,15 | 2 | 14 |
| b2 | 3 | 5,9,10 | 2 | 14 |
| d2 | 2 | 10,11 | 0 | 8 |
| f2 | 2 | 11,12 | 0 | 8 |
| g1 | 3 | 7,8,15 | 0 | 12 |
| b8 | 2 | 29,34 | 1 | 9 |
| g8 | 3 | 31,32,36 | 2 | 14 |

## Per-square height error, fully populated board

Tip height error against simulator ground truth, mm. `—` means the method produced no estimate; the reason for every one of those is in the receipt.

| square | piece | grasp | markers | charuco | points | A | B | D | D3 | FK |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a1 | r | 10.6 | 1 | 0 | 4 | — | — | — | — | 0.00 |
| h1 | r | 10.6 | 0 | 0 | 0 | — | — | — | — | 0.00 |
| a8 | r | 10.6 | 0 | 0 | 0 | — | — | — | — | 0.00 |
| h8 | r | 10.6 | 1 | 0 | 4 | — | — | +177.11 | +164.02 | 0.00 |
| a4 | — | 16.0 | 2 | 1 | 9 | -0.04 | +0.47 | -1.53 | +5.94 | 0.00 |
| h5 | — | 16.0 | 2 | 1 | 9 | +0.26 | +0.44 | +1.35 | +10.67 | 0.00 |
| d1 | q | 34.3 | 1 | 0 | 4 | — | +1.06 | -0.35 | +0.87 | 0.00 |
| e8 | k | 38.3 | 1 | 0 | 4 | — | +3.43 | -0.50 | +19.61 | 0.00 |
| d4 | — | 16.0 | 2 | 0 | 8 | +0.14 | -0.10 | +0.53 | +0.26 | 0.00 |
| e4 | — | 16.0 | 3 | 2 | 14 | +0.26 | +0.69 | -1.57 | +3.82 | 0.00 |
| d5 | — | 16.0 | 3 | 2 | 14 | -0.07 | +0.19 | -2.14 | +3.55 | 0.00 |
| e5 | — | 16.0 | 2 | 0 | 8 | +0.16 | +0.13 | +0.44 | +0.17 | 0.00 |
| b1 | n | 18.5 | 1 | 0 | 4 | — | +0.70 | -2.24 | +0.82 | 0.00 |
| f1 | b | 20.2 | 1 | 0 | 4 | — | +1.22 | -2.31 | +0.95 | 0.00 |
| a2 | p | 22.4 | 2 | 1 | 9 | +7.23 | +0.35 | -2.58 | +9.16 | 0.00 |
| c2 | p | 22.4 | 2 | 1 | 9 | +1.04 | +0.79 | -4.24 | +6.22 | 0.00 |
| e2 | p | 22.4 | 2 | 1 | 9 | +0.58 | +0.23 | -4.31 | +6.37 | 0.00 |
| b2 | p | 22.4 | 0 | 0 | 0 | — | — | — | — | 0.00 |
| d2 | p | 22.4 | 1 | 0 | 4 | — | +22.16 | +0.64 | +5.82 | 0.00 |
| f2 | p | 22.4 | 2 | 1 | 9 | +1.05 | +0.54 | -3.52 | +7.01 | 0.00 |
| g1 | n | 18.5 | 1 | 0 | 4 | — | +0.94 | -2.42 | +0.65 | 0.00 |
| b8 | n | 18.5 | 1 | 0 | 4 | — | — | +295.10 | +295.10 | 0.00 |
| g8 | n | 18.5 | 0 | 0 | 0 | — | — | — | — | 0.00 |

Empty board:

| square | markers | charuco | points | A | B | D | D3 | FK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a1 | 1 | 0 | 4 | — | +0.50 | -3.06 | +0.42 | 0.00 |
| h1 | 1 | 0 | 4 | — | +0.47 | +1.06 | +0.44 | 0.00 |
| a8 | 1 | 0 | 4 | — | +0.54 | -0.12 | +0.54 | 0.00 |
| h8 | 0 | 0 | 0 | — | — | — | — | 0.00 |
| a4 | 2 | 1 | 9 | -0.04 | +0.47 | -1.99 | +5.94 | 0.00 |
| h5 | 2 | 1 | 9 | +0.26 | +0.44 | +1.38 | +10.67 | 0.00 |
| d1 | 3 | 2 | 14 | -0.01 | -0.04 | -4.26 | +6.26 | 0.00 |
| e8 | 2 | 1 | 9 | +4.08 | +0.19 | +4.26 | +6.58 | 0.00 |
| d4 | 2 | 0 | 8 | +0.14 | -0.10 | +0.46 | +0.26 | 0.00 |
| e4 | 4 | 3 | 19 | +0.10 | +0.69 | +0.20 | +4.31 | 0.00 |
| d5 | 4 | 3 | 19 | -0.02 | +0.19 | -3.07 | +2.75 | 0.00 |
| e5 | 2 | 0 | 8 | +0.16 | +0.13 | +0.45 | +0.17 | 0.00 |
| b1 | 3 | 1 | 13 | -1.08 | +0.67 | -5.51 | +5.62 | 0.00 |
| f1 | 2 | 1 | 9 | +0.20 | +1.31 | -0.43 | +7.36 | 0.00 |
| a2 | 2 | 1 | 9 | -0.04 | +0.59 | -2.58 | +6.11 | 0.00 |
| c2 | 4 | 3 | 19 | -0.03 | +0.29 | -3.56 | +2.61 | 0.00 |
| e2 | 3 | 2 | 14 | +0.03 | +0.17 | -1.68 | +3.85 | 0.00 |
| b2 | 3 | 2 | 14 | +0.15 | +0.48 | +2.06 | +7.05 | 0.00 |
| d2 | 2 | 0 | 8 | +0.35 | +0.73 | +0.51 | +0.21 | 0.00 |
| f2 | 2 | 0 | 8 | +0.21 | +0.37 | +0.17 | +0.23 | 0.00 |
| g1 | 3 | 0 | 12 | -0.05 | -0.01 | -1.14 | +0.13 | 0.00 |
| b8 | 2 | 1 | 9 | +0.26 | +0.73 | -0.00 | +7.13 | 0.00 |
| g8 | 3 | 2 | 14 | +0.02 | +0.09 | +0.47 | +6.03 | 0.00 |

## Where it breaks

1. **No board point at all.** h1, a8, b2, g8 on the full board produce zero detectable markers and zero ChArUco corners at grasp height, so no vision estimator of any kind can report a height there. All four sit on the occupied ranks. The sweep records the count, not the reason for each missing marker; isolating which marker is covered by which piece would need a per-marker visibility pass that this run does not have.
2. **One marker, wrong branch.** A four-corner planar solve has two valid poses with almost the same residual. On the full board that produced every gross error over 10 mm:

| square | method | error mm | points |
| --- | --- | ---: | ---: |
| h8 | D | +177.1 | 4 |
| h8 | D3 | +164.0 | 4 |
| h5 | D3 | +10.7 | 9 |
| e8 | D3 | +19.6 | 4 |
| d2 | B | +22.2 | 4 |
| b8 | D | +295.1 | 4 |
| b8 | D3 | +295.1 | 4 |

   Poses B refused as physically impossible, with the residual that produced them:

| square | claimed camera height mm | residual px |
| --- | ---: | ---: |
| a1 | 539.7 | 0.76 |
| h8 | 174.7 | 1.25 |
| b8 | 615.0 | 0.36 |

   **Residual does not tell you which branch is right**: sub-pixel fits carry 100 mm-plus errors, and one plausible-looking single-marker pose (d2) was 22 mm out without looking wrong at all.
3. **More points can be worse.** On a2 (full) A had 2 markers and 4.07 px residual, and was +7.23 mm out, while B on the same frame, from one marker at 0.04 px, was +0.35 mm. A marker whose corners are off — partly cut by a piece or a jaw, or a clipped quiet zone — biases the solve; averaging it in makes the answer worse, not better.
4. **ChArUco corners are not the fallback.** The design hoped corners would carry the measurement when whole markers are gone. In this print they do not: the detector returns 0–3 corners at grasp height because the saddle corners it interpolates need detected *neighbouring* markers, which is exactly what occlusion removes.
5. **The cached plane does not save D.** Caching x/y at approach height removes one unknown, and on frames with a clean marker it works (empty board p50 1.26 mm, p95 4.26 mm, but still failing the gate). Where the only evidence is one marker (b8, h8) it inherits that marker's ambiguity and lands tens to hundreds of millimetres out. The 1-DOF structure is not what failed; the evidence was.

## Honesty: the FK baseline, and three things this run found by accident

**FK in simulation is exact, so it is not an informative baseline.** The simulator's FK *is* the model that poses the arm, so FK reproduces ground truth to machine precision (p50 0.00 mm on every square) and FK "wins" everywhere. What actually costs the rig height on the lift primitive is physical: Stage 1 measured ~4–5 mm of sag per relative move (reports/stage1_offset_by_z_20261128.json, stage1_fixed_pose_20261128.md). This sweep cannot reproduce that without inventing a disturbance model, so **the sim FK number should not be read as evidence that FK is fine** — only as evidence that the sim has no FK error to measure. The comparable question the sweep does answer is whether the vision estimators meet 1 mm; they do not.

Three findings that are not gates but matter more than the gates:

1. **The simulator renders the printed face rotated 180° in-plane** relative to `chess_sim.charuco_face.corners_mm`. Height and range are invariant under that rotation, which is why every existing solve in the repository is unaffected and nobody noticed; board-frame x/y are not, and a 7-marker view only refits to the simulator's own camera position once the rotation is applied. `stage3_1dof_height_common.marker_corners_mm` now returns the corners as drawn, and `marker_square` reports the square as drawn. Anything that uses board-frame coordinates should be re-checked against this.
2. **The calibrated mount and the rendered mount are different cameras**: the offset is 158.7 mm in the tool frame (-150.3, 49.2, 13.6 mm). `.private/phase11d/calibration.json` carries the 4c bench mount; the scene renders the B5 reference mount (`ROBOT_WRIST_CAMERA=reference`), which is the one that reproduced the real C270's image scale. The sweep applies that offset once, as a mount calibration, and reports it, rather than folding it into an error.
3. **Intrinsics must match the render, not the calibration file.** At `fovy=47°` the render's focal length is 240/tan(23.5°) = 552.0 px (47.0° vertical FOV, half-angle 23.5°; the calibration's fy = 833.014 px corresponds to 32.14° vertical, which is the measured lens). Feeding the calibration's 831.9/833.0 px into a 47° image inflates range by ~1.5×: a 7-marker view then reads 213 mm at a true 142 mm. The sweep uses the render's own pinhole (552.0 px, no distortion). Checked by reprojecting detected corners through the simulator's own camera pose.

## Recommendation

Do **not** make the 1-DOF height path the baseline. On the board the arm actually has to work — fully populated — the wrist camera at grasp height sees zero markers in 4 of 23 target squares, exactly one in 9, and never more than 3; ChArUco corners never reach the four needed. Where points exist the geometry is sound (a clean single marker measures height to better than 1 mm on the empty board), but a planar solve from one marker is branch-ambiguous and cannot tell a good pose from a 300 mm-wrong one by residual, which is precisely the failure mode that must not reach a lift. The honest next step, if height feedback is still wanted, is not a better plane solver: it is more evidence per frame — a second, oblique view, or targets on the *piece* rather than the board — and until then the lift primitive should be graded on a commanded-Δz check with a tolerance smaller than the step, not on FK alone.

## Receipts

- `/home/brian/robot-arm-sim/reports/stage3_1dof_height_20261130.json` — every per-square number, the constants, the gates and the verdicts (179 KB)
- `/home/brian/robot-arm-sim/reports/stage3_1dof_height_20261130.jsonl` — append-only per-chunk receipt written as the sweep ran
- `reports/stage3_1dof_height_frames/` — 46 annotated PNGs, one per square
- `reports/stage3_1dof_height_sweep.gif` — 47 frames (46 squares + summary), 480×442, 36.2 s, 3,047,911 B, md5 f8d33c1e22aee60135bd9d421b9eca95, verified with `ffprobe`
- `tools/stage3_1dof_height.py`, `tools/stage3_1dof_height_common.py`, `tools/stage3_1dof_height_gif.py`, `tests/test_stage3_1dof_height.py`

### Constants measured once, not per square

| constant | value | why |
| --- | --- | --- |
| mount delta (tool frame) | -150.30, 49.24, 13.56 mm | rendered mount vs calibrated mount; norm 158.75 mm |
| calibration-chain FK offset | -71.24 mm | the chain's tool frame is not the simulator's gripper site frame |

### Validity gates on the estimators

| gate | rule | purpose |
| --- | --- | --- |
| plausible pose | camera height [10.0, 400.0] mm, within 220.0 mm of the board centre | rejects a planar mirror branch instead of reporting a 540 mm camera |
| fit residual (A/B/C) | ≤ 10.0 px | a PnP that cannot reproject its own points has not measured anything |
| 1-DOF bounds (D/D3) | height pinned to 15–400 mm, x/y to ±170 mm | a planar target is always explainable by a far, tilted pose; the bound keeps the solver in the physical range |

Every rejection is listed in the receipt with the number it would have reported, under `summaries.<scene>.<method>.rejected`, so a discarded estimate is never invisible.

**Rejected, `full` / B:**

| square | reason | residual px | would have reported mm |
| --- | --- | ---: | ---: |
| a1 | implausible pose: camera height 540 mm outside 10-400 | 0.76 | 539.7 |
| h8 | implausible pose: camera 568 mm from the board centre | 1.25 | 174.7 |
| b8 | implausible pose: camera height 615 mm outside 10-400 | 0.36 | 615.0 |

### Resource use

- Peak worker RSS **2241 MB**; 4 workers, chunk 4, 46 squares, 3.6 s of square time in total. Per-square work is 0.06–0.29 s; the wall time is dominated by building the scene per worker.
- No unbounded fan-out: fixed worker count, fixed chunk, append-only receipt per chunk, RSS logged per square.

### Tests

- `tests/test_stage3_1dof_height.py`: **26 tests, 26 passing** — synthetic-plane round trip, a tilted camera, the single-marker fragility, the 1-DOF single-point case, the two-point case, the negative test (a 3 deg wrong normal must and does miss the gate by more than 1 mm), the point-count refusal, parity, marker geometry, the grasp-height table and the intrinsic derivation.
- Existing suite, `pytest tests` on this tree: **339 passed, 2 failed, 22 skipped** (168 s). Both failures are pre-existing and outside this work — `tests/test_dual.py::test_legacy_fixture_both_arms_physically_lift_and_place` (dual-arm physical lift aborts on g1f3) and `tests/test_wrist_scan_runner.py::test_runner_registers_and_labels_a_sim_board` (marker registration rejects at 225 px rms). Neither imports the Stage 3 module.

