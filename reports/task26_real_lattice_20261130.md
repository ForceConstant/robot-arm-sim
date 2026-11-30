# Task 26 · Option D — edge-lattice height on the REAL rig (empty board)

Run 2026-11-30T13:30:02-0500 → 2026-11-30T13:39:07-0500.  Board pose in use (`live/board.json`, session value): x=-11.5 y=-37.72 z=423.77 yaw=-165.5 mm/deg.

**Measurement only.** Nothing consumes this number. No deploy, no restart of `robot-live`, no change to `live/app.py`, no gripper, no push. Committed locally only.

## Camera health at start (gate 5)
- frame 0: mean_gray **94.62**, markers [10, 14, 17]
- frame 1: mean_gray **94.78**, markers [10, 14, 17, 18]
- frame 2: mean_gray **94.7**, markers [10, 14, 17, 18]
- **PASS** — well above the mean<20 dark-frame stop.

## What this can and cannot prove

**CAN prove:** under the real lens, distortion, lighting and focus the lattice recovers a metric scale; its frame-to-frame noise and repeatability at a fixed pose; how it degrades with height and with where the board sits in the frame.

**CANNOT prove — occlusion robustness.** The board is empty, which is the *best* case for marker margins — exactly the feature the 28 mm pitch disambiguation leans on. A populated board is untested here. (The wrist camera's own gripper still occludes part of the view at these standoffs; that is self-occlusion, not piece occlusion.)

**CANNOT prove — absolute height accuracy.** There is no independent datum. The only reference is the marker/ChArUco PnP solve on the *same frames*: independent geometry (known marker corners) but the same lens and the same image. Agreement is a strong consistency check on the lattice's scale; it is **not** an absolute-truth check. A physical datum (tip touching the board) is out of scope. Throughout, read "the lattice agrees with the marker solve" — never "the height is correct".

## Gates (pre-declared)

| # | Gate | Result | Verdict |
|---|---|---|---|
| 1 | Lattice on ≥90% of frames (108/120) | 73/120 = 60.8% | **FAIL** |
| 2 | \|lattice−marker\| p95 ≤3.0 mm, median ≤1.5 mm | see below | **FAIL** |
| 3 | Repeatability spread ≤1.0 mm at a fixed pose | worst 53.3 mm (central 0.4–2.2 mm) | **FAIL** |
| 4 | 0 unexpected 409s / 0 branch flips / 0 aborts | 0 faults; 6 named unreachable; no ±90 flip | **PASS** |
| 5 | Camera health checked first; stop if mean<20 | mean≈94.7 | **PASS** |

### Gate 2 — agreement (camera height above the printed plane, both estimators, same frames)

- Stage-5 validated lattice: n=36, median|Δ|=2.3 mm, p95|Δ|=26.63 mm, max=103.19 mm → **FAIL**.
- Stage-4 raw lattice: n=37, median|Δ|=1.99 mm, p95|Δ|=13.9 mm, max=15.32 mm → **FAIL**.

The aggregate FAIL is driven by two regimes, so the same number must be split to mean anything:

| subset | n | median \|Δ\| | p95 \|Δ\| | max |
|---|---|---|---|---|
| e4+d4 (board fills view) | 25 | 1.44 | 4.48 | 4.66 |
| corner squares a1/h1/h8/a8 | 12 | 5.24 | 14.55 | 15.32 |
| all frames where both exist | 37 | 1.99 | 13.9 | 15.32 |

Per square: e4 n=10 median=1.07 p95=4.64; d4 n=15 median=1.44 p95=3.43; a1 n=7 median=3.1 p95=7.03; h1 n=5 median=13.9 p95=15.04 mm. h8/a8 have no frames where both exist (the marker solve finds <2 ids there).

**So:** where the board fills the view near the centre, the lattice agrees with the marker solve to ~1.1–1.4 mm median and ~3.4–4.6 mm p95. Away from that regime it agrees poorly or not at all. Neither the median≤1.5 nor the p95≤3.0 threshold is met *over the whole run*.

### Gate 3 — repeatability at a fixed pose (5 frames)

- Worst pose spread **53.35 mm** (h8@15, few-frame wrong branch).
- Central squares (e4/d4): spreads 0.44–2.22 mm over 5 frames.
- The ≤1.0 mm threshold holds only at some central/high poses (e.g. d4@60 0.44, e4@90 0.49, e4@35 0.50); it fails at e4@120 (1.20), e4@60 (2.22) and everywhere with weak support. **FAIL overall.**

### Gate 4 — motion

- Executed-leg faults: **0**; no 409, no fault, no abort.
- Reachable and measured: **24 / 30** poses. Unreachable (dry-run refused before motion), all named:
  - **a1@120** — {"detail":"no reachable pose: off by 0.46 mm / 11.435 deg"}
  - **a1@90** — roll branch flip: target 88.07 vs now 21.98 (>45 deg)
  - **h1@120** — {"detail":"no reachable pose: off by 0.87 mm / 8.329 deg"}
  - **h8@120** — {"detail":"no reachable pose: off by 30.63 mm / 1.838 deg"}
  - **h8@90** — {"detail":"no reachable pose: off by 4.81 mm / 4.945 deg"}
  - **a8@120** — roll branch flip: target -87.98 vs now 21.98 (>45 deg)
- Roll: the configured HOME pose is `wrist_roll=22.4°`, so homing (mandated before the first leg) moves roll from the 0.09° precondition to ≈22.0°. I therefore gated on **branch** (no ±90/180 flip relative to the current pose), not the literal 0.09. No flip occurred: roll stayed 21.98° until a8@90, where the solver returned ≈−0.09° (a ~22° within-branch shift back to the original 0.09 family), and the two legs that would have flipped the wrist (a1@90 → 88°, a8@120 → −88°) were refused. If you require the *literal* 0.09° throughout, that conflicts with the configured HOME pose and needs reconciling.

## Per-pose table

| pose | cmd z | tip z (bridge) | roll | lat OK | lat cam spread | marker cam spread | marker ids | per-pose med \|Δ\| |
|---|---|---|---|---|---|---|---|---|
| e4@120 | 120 | [14.6, -12.5, 117.7] | 21.98 | 5/5 | 1.2 | 0.23 | 5 | 0.29 |
| e4@90 | 90 | [14.7, -10.7, 86.1] | 21.98 | 5/5 | 0.49 | 6.01 | 2 | 3.94 |
| e4@60 | 60 | [14.7, -9.7, 56.0] | 21.98 | 5/5 | 2.22 | None | 1 | None |
| e4@35 | 35 | [14.8, -9.4, 31.3] | 21.98 | 5/5 | 0.5 | None | 1 | None |
| e4@15 | 15 | [14.9, -7.6, 11.8] | 21.98 | 4/5 | 1.1 | None | 1 | None |
| d4@120 | 120 | [-13.6, -12.7, 117.3] | 21.98 | 5/5 | 1.06 | 0.32 | 5 | 3.21 |
| d4@90 | 90 | [-12.9, -10.0, 85.0] | 21.98 | 5/5 | 0.72 | 0.68 | 4 | 1.44 |
| d4@60 | 60 | [-12.8, -9.4, 55.7] | 21.98 | 5/5 | 0.44 | 0.91 | 3 | 0.25 |
| d4@35 | 35 | [-12.6, -8.8, 30.6] | 21.98 | 5/5 | 0.62 | None | 1 | None |
| d4@15 | 15 | [-12.2, -6.9, 11.5] | 21.98 | 0/5 | None | None | 0 | None |
| a1@60 | 60 | [-95.9, -93.7, 51.2] | 21.98 | 5/5 | 7.22 | 0.61 | 2 | 2.46 |
| a1@35 | 35 | [-96.3, -94.4, 30.4] | 21.98 | 4/5 | 2.34 | 0.17 | 2 | 4.17 |
| a1@15 | 15 | [-96.4, -94.7, 12.1] | 21.98 | 0/5 | None | None | 1 | None |
| h1@90 | 90 | [98.0, -93.9, 86.3] | 21.98 | 5/5 | 20.53 | 0.4 | 2 | 13.9 |
| h1@60 | 60 | [95.8, -91.9, 50.0] | 21.98 | 5/5 | 2.89 | None | 1 | None |
| h1@35 | 35 | [96.4, -93.7, 31.2] | 21.98 | 0/5 | None | None | 0 | None |
| h1@15 | 15 | [96.7, -94.9, 13.2] | 21.98 | 0/5 | None | None | 0 | None |
| h8@60 | 60 | [95.1, 100.0, 56.9] | 21.98 | 4/5 | 23.3 | None | 1 | None |
| h8@35 | 35 | [94.3, 100.0, 32.1] | 21.98 | 1/5 | None | None | 1 | None |
| h8@15 | 15 | [93.9, 100.2, 12.3] | 21.98 | 4/5 | 53.35 | None | 0 | None |
| a8@90 | 90 | [-96.2, 98.8, 88.4] | -0.09 | 1/5 | None | None | 1 | None |
| a8@60 | 60 | [-93.6, 99.6, 56.3] | -0.09 | 0/5 | None | None | 1 | None |
| a8@35 | 35 | [-93.5, 99.6, 31.9] | -0.09 | 0/5 | None | None | 0 | None |
| a8@15 | 15 | [-90.8, 100.6, 12.3] | -0.09 | 0/5 | None | None | 0 | None |

## Where it degrades, and why

Three distinct failure modes, all visible in the per-pose reasons and the frames:

1. **Low height (tip 15 mm, and much of 35 mm).** A close-up shrinks the field of view: only 1–2 printed squares are in frame, so `measure_grid` rejects on *"lattice too small: 4 intersections (<6)"* or *"homography only 4 inliers"*. The marker solve also collapses here (0–1 marker ids) — so at 15 mm **neither** estimator yields a height. This is a field-of-view limit, not noise.
2. **Corner squares (a8, h8).** With the board at the frame edge the two line families stop meeting at orthogonal vanishing points: a8 is rejected on *"non_orthogonal_pair"* (|cos| 0.08→0.57) on every frame, and h8 sometimes latches a wrong far plane (~290–320 mm vs ~56 mm commanded). The fit needs board on both sides of the view to constrain the VPs; at a corner it does not have it.
3. **Gripper self-occlusion + peripheral defocus.** The wrist camera's own jaw/finger occupies a large part of the frame at these standoffs and the peripheral markers are defocused, so the fit rests on 1–6 marker ids and is extrapolated over gripper/background. Long gripper edges near the board pull the VPs and pitch: at supported central poses this shows as 0.4–2.2 mm frame-to-frame noise; at h1@90 it moved the median agreement to ~14 mm.

**Does real range break it like the sim above 190 mm?** Not tested here: the brief's heights top out at 120 mm tip (~205 mm camera), below the sim's >190 mm break. Within 15–120 mm tip the real failure mode is *support and geometry* (FOV, corner VPs, occlusion), not range. A >190 mm real test would be a separate run.

## Absolute-height caveat (frame offset)

The lattice and the marker solve both report the camera's perpendicular height above the *printed* plane, so their difference is clean. Converting to tip height needs the FK camera-above-tip offset (~95–98 mm here) plus the board.json plane term; the FK camera height and the marker camera height differ by a roughly constant ~11 mm, i.e. `live/board.json` z sits ≈11 mm below the printed ChArUco plane. That constant does not affect the lattice-vs-marker comparison and is why board.json is treated as a session value, not a datum.

## Files (BC-250, committed locally, not pushed)

- `tools/task26_real_lattice_probe.py` — 19082 bytes
- `tools/task26_real_lattice_report.py` — 19729 bytes
- `reports/task26_real_lattice_20261130.json` — 151655 bytes
- `reports/task26_real_lattice_20261130.md` — 6588 bytes
- `reports/task26_real_lattice_ckpt1.gif` — 2033137 bytes
- `reports/task26_real_lattice_wrist.png` — 325104 bytes
- `reports/task26_real_lattice_thirdperson.png` — 21748 bytes
- `reports/task26_real_lattice_plots.png` — 26479 bytes
- Raw + annotated frames: `reports/task26_real_lattice_frames/` (on disk; receipt, not committed).

*No Stage 3/4/5/5b, #25, #27 or #32 receipt was modified. GIF is 24 annotated wrist frames in run order, <4 MB, ffprobe-verified.*
