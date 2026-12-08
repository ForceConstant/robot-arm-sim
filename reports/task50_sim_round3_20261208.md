# Task 50 round 3 — simulation ground-truth qualification

**Date:** 2026-12-08 · **Rig:** BC-250 `cachyos`, robot-arm-sim reference scene
(`wrist_landscape`, fovy 35.6995, 640x480, board from `live/board.json`)
**Scope:** simulation only. No hardware, no bridge, no motion, no gripper, no
`robot-live.service`, no `live_config.json` change.

---

## 0. Pre-registered gates

Fixed in `GATES` at the top of `tools/task50_sim_round3.py`, and written into
this file **before** the grid was measured: the file was created at 10:38 and
every number below comes from the run that finished at 10:50.

| gate | value | note |
|---|---|---|
| lock | **≥ 8 / 10** frames per square and standoff, with a piece standing on the square | applies to the `still` burst |
| centre accuracy | **≤ 2.0 mm** vs the projected ground-truth square centre | mm from the local truth Jacobian, not from `fix.mm_per_px` |
| stability | frame-to-frame peak-to-peak **≤ 2 px** where locked | |
| confident-wrong | a lock with confidence ≥ 0.5 and error **> 4.0 mm** (2x the centre gate) is a **failure**, never averaged away | |
| correction loop | **≤ 2 mm** final commanded error from a **3 mm** start within **8** iterations under `measured-rig` | |

Two comments on the thresholds, stated up front:

* **2.0 mm** is about 10 px at these standoffs (0.19–0.22 mm/px). Round 1's
  measured p90 was 2.4 mm against markers and round 2's single marker-checked
  empty-square fix was 0.69 mm, so 2 mm is the level at which a square is
  unambiguous for an 18–22 mm jaw span. It was not chosen after seeing the
  result.
* The **stability** gate as written cannot discriminate in the simulator: a
  rendered frame is a deterministic function of the pose, so a burst at one
  achieved pose repeats to **0.0 px** by construction. Two bursts are therefore
  reported: `still` (round 2's kind — nothing moves between frames) and
  `arrival` (ten independent arrivals at the same commanded pose under #54's
  model, each with its own settle draw). The `arrival` number is the honest
  repeatability; the `still` number is the one round 2 measured on the real arm.

---

## 1. Verdict

**A. Absolute accuracy is good at every reachable square and standoff.**
760 of 760 frames locked (10/10 in every cell; 38 pose/profile cells x 20
frames), median error **0.71 mm**, p90 **1.37 mm**, p99 1.54 mm. Exactly **one** frame of 760
exceeded the 2 mm gate (2.37 mm, a6 at 20 mm under `measured-rig`, one bad
settle draw of ten). **No confident-wrong frame.**

The error is a bias, not noise: the ten frames of a `still` burst are
identical, and the bias is **0.4–1.5 mm in board terms** (0.8–7.9 px),
always in image **−x**, growing as the standoff falls and on dark squares. That
pattern is the signature of the three-parameter *similarity* fit mapping a
projected 28 mm prior onto the printed **margin** quad, which is not similar to
it under perspective. Feeding the refiner a margin-sized prior drops the edge
residuals from up to 7.6 px to 0.2–0.5 px and raises confidence, but moves the
centre by only ~0.3 mm — the centre is far more robust than the residuals
suggest.

**B. The px/mm sign discrepancy is a convention error in round 2's analysis,
not a model bug and not a live-code bug.** In the simulator the **camera-move
Jacobian is exactly the negative of the point-move Jacobian** (max |J_cam +
J_point| = 0.15–0.37 px/mm on |J| ≈ 5–6 px/mm, across the five non-degenerate
probes). Round 2
compared a point-move number (+3.3, +2.8) with a camera-move measurement
(−1.22, −3.37) and read the sign flip as a defect. Both are correct; they
describe different motions. The servo law that follows from the correct one is
`Δ = J_point⁻¹ · offset`, and the sim reproduces round 2's failure exactly when
that step is negated (3 → 6 → 12 → … → 41.7 mm in eight iterations).

**C. The loop converges, in one correction.** From a 3 mm start: `ideal`
3.00 → 0.59 → **0.61 mm**; `measured-rig` 3.00 → 0.62 → **0.41 mm** (gate ≤2 mm,
met at iteration 1). The residual floor is the detector's own bias, and under
`measured-rig` the last ~0.4 mm is inside the play/deadband, so the arm cannot
execute it — the loop stops rather than oscillating.

**Nothing here is an IRL prediction.** The largest caveat is that the sim's
printed texture places the bright margin differently from the real board
(§6.2), which is why the sim's mm/px is off by ±15 % where the real fixture was
off by 0.7 %. The centre is unaffected; the millimetre readout is.

---

## 2. Method

`tools/task50_sim_round3.py` builds one reference scene (`ReviewRenderer`, so
the camera, the board pose and the scene are the committed ones) and then:

1. **Places one piece on the target square** with a one-piece FEN
   (`8/8/8/8/4P3/8/8/8` for a pawn on e4) through `env.reset`, which settles it
   on the board under gravity. Squares, pieces and standoffs:

   | square | square colour | piece | piece height | standoffs |
   |---|---|---|---|---|
   | e4 | light | pawn | 27.2 mm | 40 / 30 / 20 mm |
   | d4 | dark | pawn | 27.2 mm | 40 / 30 / 20 mm |
   | b2 | dark | pawn | 27.2 mm | 40 / 30 / 20 mm |
   | a6 | light | pawn | 27.2 mm | 40 / 30 / 20 mm |
   | a1 | dark | rook | 30.4 mm | 40 / 30 / 20 mm |
   | h4 | dark | pawn | 27.2 mm | 40 / 30 / 20 mm |
   | g2 | light | queen | 41.6 mm | 40 mm |

2. **Defines truth analytically.** The square centre and its four corners are
   `BoardRegistration.board_xy` at the board's `live/board.json` pose; the
   pixel truth is `CameraCalibration.from_mujoco(...).project(...)` at the
   *achieved* camera pose. No detector, no marker, no piece pose enters it. For
   a planar square the diagonal intersection is the projection of the centre
   exactly, which is the same quantity `EdgeFix.centre_px` claims to be.
3. **Poses the arm at the square centre and standoff**, solves the IK once, and
   renders two ten-frame bursts per profile:
   * `still` — one achieved pose, ten consecutive renders (round 2's burst);
   * `arrival` — the same commanded joints through ten independent
     `ServoModel` draws (`seed = BASE + k`), i.e. ten arrivals at one pose, so
     the scatter is the servo model's and not the IK's branch choice.
4. **Detects** `locate_square_edges(gray, prior_corners=<projected cell quad>)`
   — the exact board truth as the prior, which is the best case a live caller
   can have (the live prior comes from the carried plane and is ~10 px off).
5. **Scores** centre error against truth in millimetres through the local truth
   Jacobian (so a scale error cannot hide an angular one), plus scale error,
   edge residuals, confidence, support, mid-grey occlusion fraction, achieved
   standoff, and the ten-frame scatter.
6. **Validity gate.** A pose counts only if the rigid-arm IK landed within 3 mm and
   its achieved standoff is within 2 mm of the requested one. This matters: the sim
   arm **cannot reach the far rank at grasp height** — at g7/h8 it drives the
   tip to −5…−13 mm *below the board plane* and misses by 43–55 mm. Those
   measurements were discarded as bench mis-specifications, and are kept in the
   JSON for the record (§6.1). That is why the square list above stops at rank
   6 and why the queen is at g2 rather than h8.

Detection cost: **147 ms median, 152 ms p90** per call in this venv (7 Hz),
which is the detector's real budget claim for a 1–2 Hz servo loop.

---

## 3. Results — A. absolute accuracy

Ten frames per cell, truth prior, error in mm from the truth Jacobian.
Left block = rigid `ideal` arm; right block = #54 `measured-rig`.

| square | piece | standoff mm | tip − piece top | lock | err med mm | err max mm | bias (px) | scale err | err med mm | err max mm | bias (px) | scale err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e4 | P | 40 | +12.8 | 10/10 | 0.49 | 0.49 | -2.4, -0.0 | +15% | 0.58 | 0.58 | -2.8, -0.5 | +15% |
| e4 | P | 30 | +2.8 | 10/10 | 0.56 | 0.56 | -2.8, +0.3 | +16% | 0.60 | 0.60 | -3.0, -0.3 | +16% |
| e4 | P | 20 | -7.2 | 10/10 | 0.86 | 0.86 | -4.5, -0.6 | +15% | 0.74 | 0.74 | -3.8, -1.1 | +14% |
| d4 | P | 40 | +12.8 | 10/10 | 1.54 | 1.54 | -7.2, +2.0 | -5% | 1.10 | 1.10 | -4.7, -2.8 | -10% |
| d4 | P | 30 | +2.8 | 10/10 | 0.71 | 0.71 | -3.6, +0.3 | -10% | 0.91 | 0.91 | -4.5, +1.0 | -10% |
| d4 | P | 20 | -7.2 | 10/10 | 1.37 | 1.37 | -7.1, -1.7 | -10% | 1.32 | 1.32 | -7.1, +0.8 | -11% |
| b2 | P | 40 | +12.8 | 10/10 | 0.50 | 0.50 | -2.2, -1.0 | -8% | 0.43 | 0.43 | -2.0, +0.8 | -9% |
| b2 | P | 30 | +2.8 | 10/10 | 0.50 | 0.50 | -2.3, -1.2 | -8% | 0.45 | 0.45 | -2.2, +0.7 | -9% |
| b2 | P | 20 | -7.2 | 10/10 | 0.75 | 0.75 | -3.7, -1.5 | -9% | 1.48 | 1.48 | -7.9, -0.2 | -7% |
| a6 | P | 40 | +12.8 | 10/10 | 0.40 | 0.40 | -1.5, +1.3 | +17% | 0.42 | 0.42 | -1.7, +1.2 | +18% |
| a6 | P | 30 | +2.8 | 10/10 | 0.47 | 0.47 | -2.4, -0.1 | +16% | 0.32 | 0.32 | -1.0, +1.5 | +17% |
| a6 | P | 20 | -7.2 | 10/10 | 0.84 | 0.84 | -3.6, +3.0 | +20% | 0.55 | 0.55 | -2.9, -0.4 | +16% |
| a1 | R | 40 | +9.6 | 10/10 | 0.55 | 0.55 | -2.7, -0.0 | -9% | 1.27 | 1.27 | -5.8, -2.4 | -6% |
| a1 | R | 30 | -0.4 | 10/10 | 0.97 | 0.97 | -4.8, +1.4 | -9% | 1.39 | 1.39 | -4.9, +5.7 | -6% |
| a1 | R | 20 | -10.4 | 10/10 | 0.53 | 0.53 | -2.6, +1.2 | -10% | 0.71 | 0.71 | -3.4, +2.0 | -9% |
| h4 | P | 40 | +12.8 | 10/10 | 0.82 | 0.82 | -3.6, -1.7 | -11% | 0.91 | 0.91 | -4.0, -2.1 | -11% |
| h4 | P | 30 | +2.8 | 10/10 | 0.70 | 0.70 | -3.3, -1.4 | -10% | 1.17 | 1.17 | -5.2, -3.2 | -10% |
| h4 | P | 20 | -7.2 | 10/10 | 1.10 | 1.10 | -5.0, -3.5 | -9% | 1.00 | 1.00 | -5.1, -1.8 | -9% |
| g2 | Q | 40 | -1.6 | 10/10 | 0.21 | 0.21 | -0.8, -0.7 | +11% | 0.41 | 0.41 | -1.8, -1.0 | +12% |

(`tip − piece top` is negative where the jaw tip is inside the piece's bounding
height, i.e. the jaws straddle it. That is the grasp pose, not an invalid one.)

**Gate results.**

| gate | result |
|---|---|
| lock ≥ 8/10 | **pass** — 10/10 in every cell, 760/760 frames |
| centre ≤ 2.0 mm | **pass** on the median everywhere; **1 frame of 760** over the gate (2.37 mm) |
| stability ≤ 2 px | **pass for `still` (0.00 px, trivially)**; **fails for `arrival` under `measured-rig`** (32–47 px, §6.6) |
| confident-wrong | **none** — 0 frames with confidence ≥ 0.5 and error > 4 mm |
| loop ≤ 2 mm | **pass** (§5) |

**The bias is a perspective/similarity artefact, and the evidence is the
prior.** Re-refining the same frames from a 24 mm margin-sized prior:

| pose | cell prior residual | margin prior residual | margin prior confidence | centre change |
|---|---|---|---|---|
| e4 40 | 3.82 px | 0.29 px | 0.88 | +0.10 mm |
| e4 30 | 4.74 px | 0.25 px | 0.88 | −0.02 mm |
| d4 20 | 4.82 px | 0.55 px | 0.69 | 0.00 mm |
| a6 30 | 7.61 px | 0.22 px | 0.94 | −0.01 mm |
| a1 40 | 7.14 px | 0.54 px | 0.62 | −0.11 mm |

Residuals collapse by 10× and confidence rises, but the centre barely moves.
The residuals are measuring the *mismatch between the prior's size and the
print's band geometry*, not centre error. That is why the centre stays inside
the gate even when a residual is 7.6 px.

The **scale** error, by contrast, is systematic and parity-dependent — light
cells +11…+20 %, dark cells −5…−11 % — because `mm_per_px = 28 mm / mean gap`
assumes the detected bands bound the 28 mm cell, and in this print they do not
(§6.2).

---

## 4. Results — B. the px/mm convention

At three poses, `J_point` = d(pixel)/d(board mm) with the camera fixed (central
difference, ±1 mm), and `J_cam` = the image displacement of a **fixed** board
point when the *tool* is commanded ±4 mm along board x/y. Both measured two
ways: by projection, and through the detector on the rendered frames.

| pose | profile | J_point (px/mm) | J_cam (px/mm) | max &#124;J_cam+J_point&#124; | detector vs projection (max abs px/mm) |
|---|---|---|---|---|---|
| e4 40 | ideal | [[-1.14, 4.68], [5.16, 1.25]] | [[1.14, -4.53], [-5.16, -1.21]] | 0.147 | 0.11 |
| e4 40 | measured-rig | [[-1.06, 4.74], [5.24, 1.14]] | [[1.03, -4.42], [-5.23, -1.10]] | 0.322 | 0.05 |
| e4 20 | ideal | [[-1.25, 5.14], [5.90, 1.42]] | [[1.11, -5.51], [-5.91, -1.46]] | 0.370 | 0.33 |
| e4 20 | measured-rig | [[-1.18, 5.23], [6.00, 1.31]] | [[1.02, -5.54], [-6.01, -1.38]] | 0.310 | 0.52 |
| d4 30 | ideal | [[-0.27, 5.04], [5.67, 0.30]] | [[0.22, -5.23], [-5.67, -0.32]] | 0.190 | 0.53 |
| d4 30 | measured-rig | [[-0.18, 5.09], [5.73, 0.16]] | [[-0.54, -5.14], [-3.30, -0.78]] | **2.426** | 0.42 |

**Verdict: a frame/axis convention error in the round-2 analysis.** In the
simulator the two Jacobians are the same matrix negated, to 0.15–0.37 px/mm on
entries of 5–6 px/mm (2.5–6 %), at every pose — and under `measured-rig` too,
except where the play corrupts the probe itself (d4/30, called out below). A camera
translation of +d is a world translation of −d; that is an identity, not a
property of this rig. So:

* the round-2 **model** (+3.3, +2.8) is a *point-move* Jacobian;
* the round-2 **measurement** (−1.22, −3.37) is a *camera-move* one;
* the sign flip between them is what the comparison of two different quantities
  produces, and round 2's own candidate list named it ("the board rotation used
  in my projection is flipped") without being able to test it.

The consequence is the servo law, and the sim confirms it both ways: with
`Δ = J_point⁻¹ · offset` the loop lands a 3 mm error in one step; with the step
negated it grows 3 → 6 → 12 → 18 → 24 → 30 → 36 → 41.7 mm, which is the shape
of round 2's attempts A (4.19 → 5.26 → lock lost) and C (22.7 → 30.9 → 37.7).

**What remains unexplained, and is not convention:** the *direction*. The sim's
`J_cam` x-column points at −77…−99°; round 2 measured −109.9°; magnitudes differ
by 0.7–1.2×. That is rig geometry — the camera-to-tip offset, the tool axis
rotating under a commanded translation (round 2 saw the aim pixel move 5.8 px
for a 1.77 mm translation), and the board yaw. The simulator cannot settle it;
a single-joint jog (2°) with the cell measured before and after would, which is
round 2's own recommendation and still stands.

**Probe warning (new, measured).** A symmetric ±4 mm probe is not a valid
Jacobian on a rig with direction-dependent play. At d4/30 under `measured-rig`
the half-probes land on different play branches and the secant reports
`J_cam[0][0] = −0.54` where the truth is `+0.18` (the 2.43 residual in the table
above). Any live Jacobian identification must use one-directional moves, or an
amplitude large enough that lost motion is a small fraction of it.

**Is any live code wrong?** No. `live/edge_locate.py` was not changed in this
round; `locate_square_edges` returns a centre and a scale, and both were used
correctly by the bench. The sign lived in the analysis and in round 2's
throw-away servo code, not in the module. Nothing was shipped, so nothing needs
a flag.

---

## 5. Results — C. correction loop

Start 3 mm off along board +x, 8 iterations, gain 1, step cap 6 mm, the
detector's centre each iteration, `J_point` from the projection at the current
pose (the `remeasured` variant is identical, because the pose barely moves).

| profile | Jacobian sign | commanded error per iteration (mm) | final | gate |
|---|---|---|---|---|
| ideal | correct | 3.00 → 0.59 → 0.605 → 0.605 … | **0.61** | pass |
| measured-rig | correct | 3.00 → 0.62 → 0.41 → 0.407 … | **0.41** | pass |
| ideal | negated (round 2's law) | 3.00 → 5.96 → 11.95 → 17.95 → 23.94 → 29.90 → 35.83 → **41.73** | fail | fail |
| measured-rig | negated | 3.00 → 6.01 → 12.01 → 18.01 → 24.00 → 29.96 → 35.90 → **41.79** | fail | fail |

Three things to say about the converged runs:

1. **The first correction does nearly all the work.** 3 mm → 0.59 mm in one
   Newton step, which is what an exact Jacobian buys.
2. **The floor is the detector's bias, not the geometry.** The loop drives the
   *detector's* offset to zero, and at e4/40 the detector's zero is 0.5 mm from
   the truth (§3). A bias-corrected detector would take this to ~0.1 mm; the
   loop cannot do better than its sensor.
3. **Under `measured-rig` the last 0.4 mm is not executable.** The residual step
   is ~0.6 mm ≈ 0.2° of joint motion, inside the 0.88° deadband, so the arm does
   not move again and the loop stops. That is the desired behaviour (it does not
   hunt), but it means the loop's resolution is set by the servo's no-motion
   band, not by the detector.

---

## 6. Failure modes, with evidence

**6.1 The far rank is unreachable at grasp height.** At g7 and h8 the IK misses
by 43–55 mm and drives the tip to **−5.4 … −13.4 mm below the board plane**; the
camera then looks along the surface and the "measurement" is not of the
requested standoff. The detector still locked on g7 (10/10 at every height,
against the projected truth at the achieved pose), which is exactly why the
validity gate is needed: a plausible lock on a pose that should not exist is the
most dangerous kind of success. The gate is applied to the rigid-arm pose (IK error ≤ 3 mm, achieved standoff
within 2 mm), and every reported pose passes it; under `measured-rig` the play
then lowers the achieved standoff by a further 0.7–2.8 mm (§6.6), which is the
model's effect rather than a bench error.

**6.2 The print's margins do not sit where the scale model assumes — and the
sim's print is not the real print.** `mm_per_px = 28 mm / mean opposite-edge
gap` assumes the two detected bands are the two sides of the 28 mm cell. In the
sim's texture the bright ring of a light cell is centred **12 mm** from the cell
centre, so a light cell measures a **24 mm** gap (+15…20 % scale error) and a
dark cell, bracketed by its neighbours' margins, a **31 mm** gap (−5…−11 %). On
the real board round 2's d4 fixture measured **28.2 mm** (scale −0.7 %). So the
sim's parity-dependent scale is a texture-fidelity artefact, and the honest
reading is: *`fix.mm_per_px` is only right when the detected bands happen to
bracket the cell, and that is a property of the print, not of the estimator.*
`fix.offset_mm` and `fix.distance_mm` inherit the error directly — 13–20 % in
this scene. The **centre** does not: both the cell and the margin quad are
concentric, and their projected diagonal intersections coincide.

**6.3 The similarity fit carries a perspective bias.** Fitting three parameters
(one scale, one translation) to a projected 28 mm prior against a projected
24 mm (or 31 mm) feature is not a similarity under perspective, so the fit
absorbs the mismatch into a shift. Measured: 0.8–7.9 px, always image −x,
0.4–1.5 mm in board terms, worst at 20 mm and on dark cells (the bigger size
mismatch), best at 40 mm on light cells. This is the entire error budget: the
ten frames of a `still` burst are byte-identical (0.00 px). Because the sign is constant in
*image* space while the board yaw varies by 180° across the board, the cause is
in the image/estimator chain, not in the board geometry; this run localises it
but does not identify the mechanism (anisotropic texture filtering vs. the
edge-station scan order). A one-off test with a flat-shaded texture would settle
it.

**6.4 Tall pieces are fine at 40 mm, and untested below it.** The 41.6 mm queen
at g2/40 mm (tip 1.6 mm below her top, jaws straddling the crown) locks 10/10
with 0.21 mm error — the best number in the grid. At 30 and 20 mm the jaws would
be 11.6 and 21.6 mm inside the piece; those poses were not run, because on the
real arm they are a collision and the sim will not stop them. The 30.4 mm rook
at a1 was run at all three standoffs and behaves like a pawn.

**6.5 Grasp height with a pawn does not break the extrapolation.** At 20 mm the
tip is 7.2 mm below a 27.2 mm pawn's top; the jaws straddle it and the piece
covers the middle of the cell. Mid-grey fraction inside the cell rises to 0.29
median (max 0.57) but the four margins still extrapolate from their surviving
ends: 10/10 lock, 0.5–1.5 mm. This is the case the four-edge path was built for,
and it holds at the closest standoff measured.

**6.6 A re-commanded burst is not stable to 2 px on a rig with play.** Ten
independent arrivals at one commanded pose scatter **32.5–47.2 px in x and
14.5–33.6 px in y** under `measured-rig` — 6.5–9.3 mm at the board — purely from
the settle draw (0.20–0.42° per joint). Given the same frame the detector contributes **0.00 px** in
the simulator; round 2's 0.70 px on the real still arm is the rig's own jitter,
not the estimator's. The practical reading: the detector is ~1–2 orders of
magnitude more precise than the arm's repeatability, so a per-frame loop must
measure *and correct* per frame, and must not assume the previous frame's pose.
The same scatter is the reason `measured-rig`'s achieved standoff sits 0.7–2.8 mm
below the commanded one (the play lands low).

**6.7 Play asymmetry corrupts a symmetric Jacobian probe** — see §4.

---

## 7. What simulation cannot prove

* **Print fidelity.** The sim texture's margin is a symmetric bright ring; the
  real print's band sits where the marker's black border and the cell boundary
  put it. That changes `mm_per_px` by ±15 % here and by 0.7 % there (§6.2). Any
  millimetre claim from the sim transfers only as a *sensitivity*, not a
  calibration.
* **Contrast, glare, shadow.** The sim print is bimodal by construction; the
  real board has glare patches (15 % of pixels ≥250 in round 1) and a jaw shadow
  that moves with the standoff. Neither exists here.
* **Lens behaviour.** Defocus, chromatic aberration, rolling shutter and the
  real sensor's noise floor are absent. The sim's mipmapped, anisotropic
  texture filtering is a *different* blur from the real lens; it may be the
  source of the image −x bias (§6.3) and is certainly not a model of the real
  camera.
* **The actual servo mapping.** `measured-rig` is #54's joint-boundary model —
  play from `live/play_model.json`, holdcheck settle medians, a 10-count
  deadband. It is a gate profile, not a prediction: the real rig's IK, gravity
  load, link compliance and controller are outside it. The 30° direction
  difference in §4 is exactly the part it cannot explain.
* **Marker decoding and board registration.** Not exercised; truth is analytic
  here and PnP on the real board is the accuracy bottleneck round 2 documented.

---

## 8. Files, commit, reproduce

| file | what |
|---|---|
| `tools/task50_sim_round3.py` | the bench: grid, convention, loop, annotations; gates at the top |
| `tests/test_task50_sim_round3.py` | 12 tests: board geometry, J_cam = −J_point, the servo law's sign and frame (including the divergence), FEN builder, mid-grey statistic, summary scoring |
| `reports/task50_sim_round3_20261208.json` | every frame, every pose, every loop step |
| `reports/task50_sim_round3_e4_40.png`, `…_e4_20.png`, `…_h4_40.png` | truth quad (green) vs detected quad (red), centre error and confidence burned in |
| `live/edge_locate.py` | **unchanged**; no new code path needed a flag |

Tests:

```bash
cd /home/brian/robot-arm-sim
MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/test_task50_sim_round3.py tests/test_edge_locate.py
# 21 passed
```

Reproduce (≈3 min, CPU/EGL only):

```bash
cd /home/brian/robot-arm-sim
MUJOCO_GL=egl .venv/bin/python tools/task50_sim_round3.py
# smoke: --quick (one square, 40/30 mm, 3 frames)
```

**Code commit:** `59f39e0` (full `59f39e04fa1cc2a47de9448529770ac3f8178a98`) —
the bench and tests, plus one test-fixture line in `2398da3` after the first
full run. This report, its JSON and the three annotated frames are a follow-up
commit, per the task-53 convention of recording the code hash in the report.

**Arm motion this session: none.** No bridge call, no `/move`, no gripper, no
`robot-live.service` restart, no `live_config.json` change. Everything above ran
in MuJoCo on the BC-250.
