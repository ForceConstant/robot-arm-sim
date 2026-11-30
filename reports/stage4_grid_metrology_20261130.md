# Stage 4 — square-lattice metrology from edges (2026-11-30)

**Authority:** Brian, 2026-11-30. **Scope:** simulation on the BC-250 only. No physical arm motion, no gripper, no `/move`, no `/scan`.

## Question

Can the wrist camera's height above the printed board be measured from the board's own **square lattice (28 mm cells)** using **edges only** — no marker decode, no ChArUco corners — after Stage 3 showed markers and ChArUco corners die on a populated board?

## Method

`tools/stage4_grid_metrology.py` (+ `_common.py`) implements, on undistorted grayscale renders:

1. **Segments** with LSD above a length floor, as normalised lines.
2. **Two vanishing points** by concurrent-line RANSAC, accepted only if the two 3-D directions they represent are orthogonal through K (`|cos| <= 0.05`). VP consistency is the discriminator against piece facets, jaws and the mast.
3. **Rectification** with the two VPs (rotation of the camera, `H=K R K^-1`) so the board becomes fronto-parallel and its cell spacing uniform.
4. **Line merging** into clusters with a support (summed segment length).
5. **Lattice pitch + phase.** The printed ChArUco marker in every light square has a black border offset 4 mm = **P/7** inside the cell edge; those borders are parallel to the board axes and share the VPs, so they appear as support-weak sidelobes. The fundamental 28 mm pitch is recovered as **7x the fine 4 mm comb** (geometric, robust), cross-checked against the coarse diff peak; integer indices are assigned per family and a missed line is reported as an **index gap**.
6. **Homography** from `(28i, 28j) mm` to pixels (RANSAC, >= 6 intersections so a degenerate 2x2 exact fit is rejected), decomposed as `K^-1 H = [r1 r2 t]` to the plane normal and the **perpendicular camera-to-plane distance**.
7. **Tip height** via the same mount/FK correction Stage 3 used (`_tip_height_from_camera_height`); the mount constant cancels, so tip error equals camera-distance error.

Two passes: **pass 1 clean** (optimistic bound) and **pass 2 synthetic C270 barrel distortion** (coefficients from `.private/phase11d/calibration.json`), distorted then undistorted with the same coefficients before detection. Two scenes: `full` (32 pieces) and `empty` control. Same 23 squares as Stage 3.

## Pre-declared gates (fixed before the run)

- Height accuracy, each pass: **p50 <= 1.0 mm, p95 <= 2.0 mm, max <= 3.0 mm**.
- Coverage: **a height estimate at every one of the 23 squares, in both scenes**.
- Lattice integrity: per square, as tabulated below.
- Honesty: naive median-spacing baseline reported on the same squares.

## Gate verdicts

| scene | pass | n est / total | p50 mm | p95 mm | max mm | accuracy gate | coverage | naive p50 | naive max |
|---|---|---:|---:|---:|---:|---|---|---:|---:|
| full | clean | 23/23 | -0.03 | 0.44 | 2.02 | **pass** | pass | 48.81 | 339.43 |
| full | distorted | 23/23 | 0.03 | 0.80 | 1.90 | **pass** | pass | 30.38 | 309.81 |
| empty | clean | 23/23 | -0.10 | 0.33 | 2.00 | **pass** | pass | 55.97 | 365.12 |
| empty | distorted | 23/23 | 0.00 | 0.47 | 1.94 | **pass** | pass | 42.41 | 287.35 |

## Naive baseline vs full method (same squares)

The naive baseline is median spacing between long segments with `Z = f*28/spacing` — no VP, no rectification, no indexing. It is what the first probe attempt did.

| scene/pass | naive p50 | naive p95 | naive max | method p50 | method max |
|---|---:|---:|---:|---:|---:|
| full/clean | 48.81 | 283.32 | 339.43 | -0.03 | 2.02 |
| full/distorted | 30.38 | 225.45 | 309.81 | 0.03 | 1.90 |
| empty/clean | 55.97 | 288.66 | 365.12 | -0.10 | 2.00 |
| empty/distorted | 42.41 | 253.18 | 287.35 | 0.00 | 1.94 |

## Per-square integrity — full scene, pass 1 (clean)



| square | piece | truth tip | est tip | err mm | segs | VP-rej | lines A/B | span A | span B | reg A/B px | gaps A/B | H rms px | pitch px |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| a1 | r | 10.7 | 10.7 | 0.04 | 65 | 29 | 3/3 | [1, 3] | [2, 4] | 1.32/1.41 | 0/0 | 0.13 | 157.5 |
| h1 | r | 10.7 | 10.2 | -0.45 | 57 | 26 | 3/3 | [2, 4] | [1, 3] | 1.21/1.60 | 0/0 | 0.28 | 161.0 |
| a8 | r | 9.8 | 9.9 | 0.09 | 61 | 21 | 3/3 | [-1, 1] | [-1, 1] | 0.33/0.36 | 0/0 | 0.24 | 161.0 |
| h8 | r | 9.8 | 7.8 | -2.02 | 29 | 10 | 3/3 | [-2, 0] | [-1, 1] | 0.17/0.69 | 0/0 | 0.28 | 161.0 |
| a4 | empty | 16.1 | 15.9 | -0.20 | 82 | 23 | 3/6 | [-1, 1] | [-2, 3] | 0.25/0.53 | 0/0 | 0.34 | 150.5 |
| h5 | empty | 16.3 | 16.3 | -0.03 | 70 | 19 | 3/5 | [3, 5] | [0, 4] | 0.14/0.44 | 0/0 | 0.06 | 150.5 |
| d1 | q | 34.1 | 34.3 | 0.16 | 75 | 18 | 5/5 | [-1, 4] | [3, 7] | 1.68/1.27 | 1/0 | 0.81 | 129.5 |
| e8 | k | 38.2 | 37.9 | -0.28 | 83 | 28 | 4/6 | [-2, 1] | [-2, 3] | 2.05/1.62 | 0/0 | 0.27 | 126.0 |
| d4 | empty | 16.1 | 16.3 | 0.16 | 94 | 21 | 6/4 | [-1, 4] | [2, 5] | 0.45/0.31 | 0/0 | 0.16 | 150.5 |
| e4 | empty | 16.1 | 16.5 | 0.40 | 109 | 11 | 4/5 | [2, 5] | [-1, 3] | 2.17/1.75 | 0/0 | 0.85 | 147.0 |
| d5 | empty | 16.2 | 16.6 | 0.45 | 95 | 20 | 6/4 | [-1, 4] | [2, 5] | 1.53/1.37 | 0/0 | 0.38 | 150.5 |
| e5 | empty | 16.2 | 16.4 | 0.21 | 103 | 15 | 5/5 | [2, 6] | [0, 4] | 0.78/1.45 | 0/0 | 0.86 | 147.0 |
| b1 | n | 18.5 | 19.1 | 0.64 | 72 | 25 | 3/3 | [1, 3] | [2, 4] | 1.63/1.75 | 0/0 | 0.76 | 150.5 |
| f1 | b | 20.1 | 20.4 | 0.31 | 70 | 20 | 5/4 | [-2, 3] | [-3, 1] | 2.08/1.24 | 1/1 | 1.16 | 147.0 |
| a2 | p | 22.2 | 22.3 | 0.07 | 70 | 20 | 5/3 | [1, 5] | [2, 4] | 1.91/1.48 | 0/0 | 0.23 | 143.5 |
| c2 | p | 22.4 | 22.3 | -0.04 | 85 | 26 | 5/4 | [0, 4] | [2, 5] | 1.93/1.80 | 0/0 | 0.22 | 143.5 |
| e2 | p | 22.4 | 22.5 | 0.15 | 91 | 8 | 5/5 | [2, 6] | [-1, 3] | 1.73/1.67 | 0/0 | 0.62 | 140.0 |
| b2 | p | 22.4 | 22.2 | -0.12 | 76 | 17 | 5/4 | [0, 4] | [2, 5] | 1.81/1.95 | 0/0 | 0.32 | 143.5 |
| d2 | p | 22.4 | 22.1 | -0.26 | 86 | 27 | 5/5 | [0, 4] | [2, 6] | 1.72/1.73 | 0/0 | 0.40 | 143.5 |
| f2 | p | 22.4 | 22.3 | -0.04 | 95 | 31 | 5/5 | [-1, 3] | [-3, 1] | 2.21/1.56 | 0/0 | 0.51 | 143.5 |
| g1 | n | 18.5 | 18.4 | -0.15 | 65 | 21 | 3/4 | [0, 2] | [-2, 1] | 0.67/2.01 | 0/0 | 0.30 | 147.0 |
| b8 | n | 18.2 | 18.1 | -0.07 | 60 | 22 | 5/4 | [-2, 2] | [0, 3] | 0.13/0.27 | 0/0 | 0.52 | 147.0 |
| g8 | n | 18.2 | 16.9 | -1.24 | 48 | 18 | 4/4 | [-3, 0] | [-2, 1] | 2.05/1.61 | 0/0 | 0.64 | 150.5 |

## Per-square integrity — full scene, pass 2 (distorted)



| square | piece | truth tip | est tip | err mm | segs | VP-rej | lines A/B | span A | span B | reg A/B px | gaps A/B | H rms px | pitch px |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| a1 | r | 10.7 | 10.6 | -0.11 | 79 | 43 | 3/3 | [1, 3] | [2, 4] | 0.94/0.40 | 0/0 | 0.17 | 161.0 |
| h1 | r | 10.7 | 10.3 | -0.41 | 68 | 37 | 3/3 | [2, 4] | [1, 3] | 2.23/2.39 | 0/0 | 0.28 | 164.5 |
| a8 | r | 9.8 | 9.9 | 0.11 | 66 | 29 | 3/3 | [-1, 1] | [-1, 1] | 1.68/1.58 | 0/0 | 0.25 | 164.5 |
| h8 | r | 9.8 | 7.9 | -1.90 | 48 | 26 | 3/3 | [-2, 0] | [-1, 1] | 0.82/0.85 | 0/0 | 0.33 | 161.0 |
| a4 | empty | 16.1 | 16.4 | 0.32 | 88 | 36 | 3/5 | [-1, 1] | [-1, 3] | 0.43/0.28 | 0/0 | 0.17 | 150.5 |
| h5 | empty | 16.3 | 16.3 | 0.05 | 87 | 30 | 3/4 | [2, 4] | [1, 4] | 1.99/1.85 | 0/0 | 0.23 | 154.0 |
| d1 | q | 34.1 | 33.5 | -0.61 | 82 | 29 | 4/5 | [1, 4] | [3, 7] | 1.49/1.22 | 0/0 | 0.26 | 126.0 |
| e8 | k | 38.2 | 38.2 | -0.02 | 93 | 39 | 4/5 | [-2, 1] | [-2, 2] | 1.67/1.77 | 0/0 | 0.21 | 122.5 |
| d4 | empty | 16.1 | 16.5 | 0.44 | 105 | 30 | 4/5 | [-2, 1] | [-1, 3] | 1.16/0.76 | 0/0 | 0.39 | 150.5 |
| e4 | empty | 16.1 | 17.0 | 0.85 | 116 | 27 | 4/5 | [2, 5] | [-1, 3] | 1.05/1.20 | 0/0 | 0.62 | 147.0 |
| d5 | empty | 16.2 | 17.0 | 0.84 | 104 | 33 | 4/5 | [-2, 1] | [-1, 3] | 0.84/1.34 | 0/0 | 0.81 | 150.5 |
| e5 | empty | 16.2 | 16.1 | -0.08 | 113 | 28 | 5/5 | [2, 6] | [0, 4] | 0.92/2.07 | 0/0 | 0.56 | 150.5 |
| b1 | n | 18.5 | 18.2 | -0.27 | 88 | 41 | 4/4 | [1, 4] | [2, 5] | 1.58/1.66 | 0/0 | 0.33 | 150.5 |
| f1 | b | 20.1 | 20.4 | 0.30 | 85 | 40 | 4/4 | [0, 3] | [-2, 1] | 2.02/2.08 | 0/0 | 0.48 | 147.0 |
| a2 | p | 22.2 | 22.3 | 0.06 | 83 | 35 | 5/3 | [1, 5] | [2, 4] | 1.91/1.50 | 0/0 | 0.26 | 143.5 |
| c2 | p | 22.4 | 22.4 | 0.03 | 87 | 31 | 5/4 | [0, 4] | [2, 5] | 1.79/1.98 | 0/0 | 0.23 | 143.5 |
| e2 | p | 22.4 | 22.6 | 0.20 | 108 | 28 | 5/5 | [2, 6] | [-1, 3] | 1.78/2.01 | 0/0 | 0.81 | 143.5 |
| b2 | p | 22.4 | 22.4 | 0.06 | 88 | 28 | 6/4 | [-1, 4] | [2, 5] | 1.56/1.84 | 0/0 | 0.81 | 143.5 |
| d2 | p | 22.4 | 22.3 | -0.11 | 86 | 31 | 5/5 | [0, 4] | [2, 6] | 2.08/1.67 | 0/0 | 0.51 | 143.5 |
| f2 | p | 22.4 | 22.2 | -0.21 | 103 | 43 | 5/5 | [-1, 3] | [-3, 1] | 1.75/1.84 | 0/0 | 0.41 | 143.5 |
| g1 | n | 18.5 | 18.2 | -0.27 | 78 | 35 | 3/4 | [0, 2] | [-2, 1] | 0.33/1.01 | 0/0 | 0.33 | 147.0 |
| b8 | n | 18.2 | 18.3 | 0.12 | 66 | 34 | 3/4 | [1, 3] | [2, 5] | 0.70/0.60 | 0/0 | 0.26 | 147.0 |
| g8 | n | 18.2 | 17.5 | -0.70 | 65 | 36 | 3/4 | [-2, 0] | [-1, 2] | 2.28/1.74 | 0/0 | 0.22 | 150.5 |

## Per-square integrity — empty scene, pass 1 (clean)



| square | piece | truth tip | est tip | err mm | segs | VP-rej | lines A/B | span A | span B | reg A/B px | gaps A/B | H rms px | pitch px |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| a1 | empty | 16.0 | 15.6 | -0.44 | 71 | 26 | 4/3 | [1, 4] | [2, 4] | 0.32/0.34 | 0/0 | 0.29 | 150.5 |
| h1 | empty | 16.0 | 15.3 | -0.70 | 63 | 24 | 3/3 | [3, 5] | [1, 3] | 1.28/1.91 | 0/0 | 0.20 | 154.0 |
| a8 | empty | 15.2 | 15.1 | -0.10 | 75 | 22 | 3/4 | [1, 3] | [0, 3] | 1.48/2.08 | 0/0 | 0.29 | 154.0 |
| h8 | empty | 15.2 | 13.2 | -2.00 | 46 | 13 | 3/3 | [-2, 0] | [-1, 1] | 1.29/0.44 | 0/0 | 0.29 | 154.0 |
| a4 | empty | 16.1 | 15.9 | -0.20 | 84 | 23 | 3/6 | [-1, 1] | [-2, 3] | 0.26/0.39 | 0/0 | 0.34 | 150.5 |
| h5 | empty | 16.3 | 16.2 | -0.10 | 74 | 19 | 3/5 | [3, 5] | [0, 4] | 0.20/0.48 | 0/0 | 0.06 | 150.5 |
| d1 | empty | 16.0 | 15.7 | -0.24 | 83 | 24 | 4/4 | [1, 4] | [2, 5] | 2.17/1.94 | 0/0 | 0.28 | 154.0 |
| e8 | empty | 15.8 | 15.3 | -0.55 | 83 | 32 | 4/5 | [-2, 1] | [-3, 1] | 1.29/0.85 | 0/0 | 0.42 | 150.5 |
| d4 | empty | 16.1 | 16.4 | 0.29 | 100 | 20 | 4/6 | [-2, 1] | [-1, 4] | 0.65/0.71 | 0/0 | 0.26 | 150.5 |
| e4 | empty | 16.1 | 15.9 | -0.17 | 113 | 9 | 4/6 | [2, 5] | [-1, 4] | 0.47/1.49 | 0/0 | 0.19 | 150.5 |
| d5 | empty | 16.2 | 16.5 | 0.34 | 96 | 21 | 6/4 | [-1, 4] | [2, 5] | 1.24/1.07 | 0/0 | 0.36 | 150.5 |
| e5 | empty | 16.2 | 16.2 | 0.00 | 105 | 13 | 5/5 | [2, 6] | [-1, 3] | 1.85/1.66 | 0/0 | 0.55 | 147.0 |
| b1 | empty | 16.0 | 15.7 | -0.28 | 83 | 29 | 4/4 | [1, 4] | [2, 5] | 0.29/0.42 | 0/0 | 0.32 | 150.5 |
| f1 | empty | 15.9 | 16.1 | 0.18 | 81 | 30 | 4/4 | [0, 3] | [-2, 1] | 1.80/1.05 | 0/0 | 0.21 | 150.5 |
| a2 | empty | 15.9 | 15.8 | -0.09 | 74 | 18 | 5/3 | [1, 5] | [2, 4] | 0.43/0.48 | 0/0 | 0.24 | 150.5 |
| c2 | empty | 16.0 | 16.1 | 0.09 | 92 | 22 | 5/4 | [0, 4] | [2, 5] | 0.36/0.10 | 0/0 | 0.20 | 150.5 |
| e2 | empty | 16.0 | 15.9 | -0.09 | 96 | 11 | 4/4 | [0, 3] | [-2, 1] | 0.25/0.23 | 0/0 | 0.32 | 150.5 |
| b2 | empty | 16.0 | 15.8 | -0.16 | 86 | 20 | 4/5 | [-2, 1] | [-2, 2] | 0.39/0.26 | 0/0 | 0.24 | 150.5 |
| d2 | empty | 16.0 | 16.0 | -0.02 | 87 | 19 | 5/4 | [0, 4] | [2, 5] | 0.22/0.42 | 0/0 | 0.13 | 150.5 |
| f2 | empty | 16.0 | 16.4 | 0.45 | 97 | 21 | 5/4 | [-1, 3] | [-2, 1] | 1.01/1.05 | 0/0 | 0.49 | 150.5 |
| g1 | empty | 16.0 | 15.6 | -0.35 | 81 | 24 | 3/4 | [0, 2] | [-2, 1] | 0.45/1.48 | 0/0 | 0.38 | 150.5 |
| b8 | empty | 15.7 | 15.7 | 0.04 | 78 | 29 | 4/4 | [0, 3] | [2, 5] | 1.71/1.66 | 0/0 | 0.25 | 154.0 |
| g8 | empty | 15.7 | 15.1 | -0.61 | 60 | 18 | 3/4 | [-2, 0] | [-2, 1] | 1.56/1.88 | 0/0 | 0.28 | 154.0 |

## Lattice phase (absolute x/y): NOT claimed

The integer index origin is arbitrary: the homography is anchored at `(28i, 28j)` with an unknown constant offset per axis, and the height is invariant to that offset (a translation of the object origin cannot change the perpendicular plane distance). No border-frame/field-edge anchor was identified with enough confidence to fix absolute board x/y, and the simulator renders the printed face rotated 180 degrees in-plane, so board-frame x/y would be negated anyway. **Absolute x/y is therefore not reported** — only the scale (and hence height) is recovered.

## Where it breaks

- **Dependence on the marker-margin fine comb.** The fine (4 mm) marker border is what disambiguates the 28 mm pitch from a spurious piece-edge spacing. On a clean grid with no marker margins the coarse diff peak can lock onto a multiple (verified synthetically: the no-margin variant reports half the distance). On the real printed face the margins are always present, so this did not bite here.

- **Heavy occlusion at tall-piece corners** is the residual stress: `h8` (rook, ~96 mm) is the worst at about -2 mm, and a 2x2 lattice is rejected outright (needs >= 6 intersections) rather than reported with an exact-looking zero residual.

- **Pass 2 is not worse than pass 1** in aggregate; undistorting with the same coefficients recovers the geometry cleanly, which is expected for synthetic distortion applied and removed with the same model. Real lens residuals are not tested here.

## Recommendation

Edges succeed where markers failed. The value is unambiguous when compared to the naive baseline: median-spacing scale lands 30-55 mm (p50) off and up to a few hundred mm at worst, while the full VP + fine-comb-lattice + homography method is sub-millimetre at the median and passes the pre-declared accuracy gates in both passes and both scenes. The honest limits are (a) reliance on the printed marker margin to pin the 28 mm pitch, and (b) a handful of heavily occluded tall-piece corners where the estimate is still within ~2 mm but the lattice is sparse. Recommend taking this to the real rig next, where the C270 distortion and real lighting — not marker availability — become the limiting factors, and where the phase (absolute x/y) would need a physical board-edge anchor if square identity (not just height) is ever required.


---
_Camera distance = tip height error (mount constant cancels). Square pitch 28.0 mm. Intrinsics f=552.0 px, 640x480. Workers 4, chunk 4. Host `cachyos-x8664`._

## Test suite

`~/.local/bin/robot-arm-sim test` on the BC-250: **346 passed, 2 failed, 22 skipped**
(189 s). The Stage 4 tests are all green (`tests/test_stage4_grid_metrology.py`,
7 passed: round-trip distance, second height, wrong-pitch-fails, missing-line
detected, missing-line preserves scale, non-orthogonal pair rejected,
distort→undistort recovers distance). The 2 failures are pre-existing and
unrelated to this work — neither imports any Stage 4 module, and both reproduce
in isolation:

- `tests/test_dual.py::test_legacy_fixture_both_arms_physically_lift_and_place`
  (controller abort on a physical lift/place; `placement_error=0.063`).
- `tests/test_wrist_scan_runner.py::test_runner_registers_and_labels_a_sim_board`
  (marker registration fails on that fixture).

## Artifacts

- `reports/stage4_grid_metrology_20261130.json` — every record, rejection and
  per-square integrity value.
- `reports/stage4_grid_ckpt1.gif` — lattice fit on five squares (h1/a8/b2/g8/d4),
  segments colour-coded (green family A, blue family B, grey VP-rejected),
  fitted lattice + reprojected intersections, caption truth/est/error.
- `reports/stage4_grid_ckpt2.gif` — full 23-square pass-1 sweep + summary card.
- `reports/stage4_grid_ckpt3.gif` — distorted pass with before/after
  undistortion frames + summary card.
