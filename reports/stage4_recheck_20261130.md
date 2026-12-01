# #1 recheck — Stage 4's estimator and gates on the 2026-11-30 capture path

2026-11-30. `tools/stage4_recheck.py`. Camera `wrist_landscape`, fovy 35.6995,
board `live/board.json`, populated board. Squares h1, a8, b2, g8, e4, d4 at tip
120, 90, 60, 35, 20, 12 mm — the four worst corners, the marker-poor squares and
two central controls. Ground truth is the simulator's camera height.

Both passes of the original run are reproduced: **clean** (the render as it is) and
**distorted** (through the measured C270 barrel distortion and back through
undistort, which is what the rig delivers).

## Pre-declared gates (Stage 4's own, unchanged)

p50 ≤ 1.0 mm, p95 ≤ 2.0 mm, max ≤ 3.0 mm.

## Verdict

| estimator | pass | n | p50 | p95 | max | gate |
|---|---|---|---|---|---|---|
| stage4 | clean | 29/36 | 0.246 | 0.811 | 1.639 | **PASS** |
| stage4 | distorted | 29/36 | 0.307 | 1.038 | 1.161 | **PASS** |
| stage5 | clean | 29/36 | 0.246 | 0.811 | 1.639 | **PASS** |
| stage5 | distorted | 29/36 | 0.307 | 1.038 | 1.161 | **PASS** |

**Stage 4's PASSED verdict is confirmed on the camera that matches the rig.**

The distortion pass costs little: p50 0.246 → 0.307 mm, p95 0.811 → 1.038 mm. The
max actually falls (1.639 → 1.161 mm) because the worst clean-render pose is one the
distortion pass loses entirely rather than mis-measures. Both estimates are far
inside the gates.

## Coverage

Measured on **29 of 36** poses (81%). The 7 misses are the ones #39 now tracks:
`a8` at camera 215 mm (4 lattice intersections, needs 6) and every `g8` pose below
120 mm (`non_orthogonal_pair`, the vanishing-point families nearly parallel). They
are named, not silent, and they are geometric — not occlusion, not the camera.

Stage 4's gates never gated coverage, so this does not change the verdict; it is the
same hole the #26 spot-check found, and it is under repair in #39.

## Method note

The original harness renders `env.render(camera=Camera.WRIST)` and reads a `K`
tied to that lens, so its numbers came from a view rotated ~90° from the rig. Porting
it means changing camera, `K`, board and pose path together; half-patching it would
produce authoritative-looking numbers that are not. This recheck reuses Stage 4's
**estimator** and its **gates** on a correctly built frame.

## Scope

Measurement only. No deploy, no restart of `robot-live`, no change to `live/app.py`,
no gripper, no motion, no push. Sim renders on the BC-250, committed locally.
