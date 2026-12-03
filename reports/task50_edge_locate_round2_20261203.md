# Task 50 round 2 — the target square from its own four marked edges

**Date:** 2026-12-03 · **Rig:** BC-250 `cachyos`, robot-arm-sim, wrist camera
**Scope:** measurement module + tests + this report. No deploy, no
`robot-live.service` restart, no `live/app.py` move-path change, no gripper
actuation. The pawn on e4 was never touched; the arm was homed at the end.

---

## 1. Verdict

**With the pawn standing on e4 and the arm still at 40 mm, the four-edge
detector locks on 10 of 10 consecutive frames, and the ten centres agree within
0.70 × 0.39 px (peak-to-peak).** Round 1 scored 1/10 on the same kind of pose;
its bracket, re-measured today at the aim point, scores **0/10**.

The square's scale now comes from the measured **28 mm pitch** (the quad side),
not the blurry 4 mm margin width. On the only frame in this task with a marker
ground truth (the committed 30.3 mm d4 fixture, four tags, empty square) the
centre is **0.69 mm** from the marker solve and the scale is **0.1725 mm/px
against the markers' 0.1738 (−0.7 %)**.

**With the piece present, absolute accuracy against markers is bounded, not
measured.** The five markers that are visible around the pawn do not decode
reliably at this pose: a 2× upscaled, sharpened detector returns one solid id
(29; reprojection 0.5 px) and occasional false ids, and a single 20 mm tag
400 px away from e4 has a two-fold pose ambiguity that moves the projected e4
centre by 20 px depending on branch. The honest statement is therefore:
**piece-present measurement is proven stable and internally consistent
(0.7 px scatter, 0.3–1.0 px edge residuals), and its absolute scale is
marker-checked on the empty fixture to 0.7 %, but there is no marker-based
absolute centre for the occluded square on this board at this pose.**

**The servo payoff is a clear negative.** Four closed-loop attempts are
recorded below; all diverged. The stable reference is real (the 10/10 burst is
sub-pixel), but the mapping from a `rel` command to scene motion could not be
established reliably in this session: the measured scene Jacobian is
**(−1.22, −3.37) px/mm** for board +x, while the projection model built from
the same board frame says **(+3.3, +2.8) px/mm** — opposite sign — and the aim
pixel itself moves 5–8 px under a 1.8 mm "pure translation" because the IK
changes the tool axis. Until that axis convention is pinned down, a
model-driven loop is unsafe, and this report says so with the numbers instead
of shipping a divergent one.

---

## 2. Why round 1 failed in service (reproduced today)

Round 1's detector brackets the aim with whichever two strip pairs survive and
intersects their diagonals. Re-run today on the still arm with the pawn on e4:

| detector | frames locking at the aim |
|---|---|
| round 1 `locate_square` | **0 / 10** |
| round 2 `locate_square_edges` | **10 / 10** |

The pawn cuts the middle of two margins and the jaws cross the field, so the
innermost surviving pair is not the target cell's pair. With the piece present
the bracket also flips by about a cell between frames — the round-1 report's
`31 → 50 → 84 → 34 → 53 px` oscillation.

---

## 3. Method

`live/edge_locate.py` keeps its existing API and adds a four-edge path:

1. **Predict the cell.** The target square is known (the aim is over it, and
   the board frame gives its four corners). Pass the predicted quad as
   `prior_corners`; without a prior the round-1 bracket is used as a seed, so
   the API still works on an empty square.
2. **Measure each of the four edges separately.** For each predicted edge, 41
   perpendicular profiles are sampled along it (±40 px in pass 1, ±18 px in
   pass 2). A bright-band filter scores every station; the chosen band is the
   one maximising `response − 2.5·|offset|`, which prefers the true margin
   without letting a weak near-noise band win. The surviving stations are
   fitted as a straight line in (station, offset) space, robustly, so the line
   is **extrapolated across the piece** from its surviving ends. Each edge
   therefore reports its own support, width and residual.
3. **Combine the four edges rigidly.** Four free lines are bistable; a
   *similarity* of the predicted cell is not. At each edge midpoint the model
   is `offset_i = (s − 1)·d_i + n_i·t` (three parameters: scale `s`,
   translation `t`), solved by weighted least squares with outlier rejection
   and a ±35 % scale clamp. Opposite-side disagreement therefore becomes a
   size correction, not a warped quad. A point-symmetry step removes a warped
   seed before the fit.
4. **Centre and scale.** The centre is the intersection of the quad's
   diagonals (the projective centre). The scale is `28 mm / mean opposite-edge
   gap` — the printed pitch, measured in the same frame. The 4 mm margin width
   is no longer used for scale.
5. **Gate.** `SquareGate` holds the last accepted centre; a new fix is accepted
   only within `max_jump_px` (6 px here). A jump is reported as `held`, a run
   of misses as `lost`, and no first fix as `no-lock`. There is no path that
   returns a new confident number after a jump.

API:

```python
fix = el.locate_square_edges(gray, prior_corners=predicted_quad)   # EdgeFix | None
fix.centre_px, fix.corners_px, fix.edges, fix.mm_per_px, fix.confidence
fix.offset_mm(aim_uv), fix.distance_mm(aim_uv), fix.as_dict(aim_uv)
gate = el.SquareGate(max_jump_px=6.0); gate.update(fix)   # state/accepted/centre
```

---

## 4. Stability — the acceptance criterion

Ten frames, still arm, pawn on e4, tool **39.6 mm above the board plane**
(the live board frame; `live/board.json`'s z is 15 mm lower — see §7).
Seed = the live board's projected e4 cell.

| frame | gate state | centre px | mm/px |
|---|---|---|---|
| 0 | locked | 182.10, 246.00 | 0.2087 |
| 1 | tracked | 182.40, 245.90 | 0.2104 |
| 2 | tracked | 182.60, 245.90 | 0.2106 |
| 3 | tracked | 182.70, 245.80 | 0.2107 |
| 4 | tracked | 182.60, 245.80 | 0.2105 |
| 5 | tracked | 182.60, 245.80 | 0.2106 |
| 6 | tracked | 182.80, 245.60 | 0.2102 |
| 7 | tracked | 182.70, 245.80 | 0.2109 |
| 8 | tracked | 182.70, 245.90 | 0.2108 |
| 9 | tracked | 182.70, 245.80 | 0.2104 |

**10/10 locked; peak-to-peak 0.70 px in x, 0.39 px in y** (≈0.15 mm and
0.08 mm at 0.21 mm/px). The gate accepted all ten; the same code holds a
20 px jump and reports `lost` after misses (unit tests).

**Seed invariance:** the same frame refined from the live-board seed and from
`live/board.json`'s seed (15 mm apart in z, 15 mm in x/y) gives centres
1.21 px apart, i.e. the result is driven by the data, not the seed.

---

## 5. Accuracy against markers

**Captured-frame fixture, piece present (regression anchor).**
`reports/task50_round2_fixture.png` is the 40 mm e4 frame above;
`..._fixture.json` stores the median of the ten fixes. The test asserts a
2 px / 5 % regression band. This is an anchor, not ground truth.

**Marker ground truth, empty square.** On the committed 30.3 mm d4 fixture
(four ArUco tags, no piece) the four-edge centre is **3.95 px = 0.69 mm** from
the Board.solve/Board.grid marker centre, and the scale is **0.1725 vs
0.1738 mm/px (−0.7 %)**; side ratio 1.09. Round 1 on the same frame was
1.37 mm (and 0.164 mm/px).

**With the piece, at the grasp pose.** Only marker 29 decodes solidly; single
20 mm tags carry the planar two-fold ambiguity, and extrapolating 400 px across
the cell from it moved e4 by ~20 px between branches. A joint solve from the
false ids (17/26) gave 21–100 px residuals. No usable marker pose exists at
this pose, so the piece-present number is stated as a bound (§1), not converted
into a false millimetre claim.

---

## 6. The servo payoff — measured negative

All legs were `rel` moves printed before sending, dry-run first; no 409, no
fault, gripper stayed at **37.95** and was never actuated.

**Attempt A — aim-projection Jacobian** (columns = d(aim pixel)/d(board mm),
gain 0.8, 6 mm cap). Sequence of |error| (centre − aim):

```
4.19 mm  →  2.35 mm  →  5.26 mm  →  no lock
```

The first leg reduced the error, the x component then overshot and the next
step drove the square out of the refined window.

**Attempt B — image registration** (phase correlation between frames). Rejected:
the 28 mm printed period makes the correlation lock one cell out (measured
shifts of (1.2,−15.0) px for a 3 mm move intended to be ~15 px), so it cannot
track this board. The loop built on it diverged to 34 mm.

**Attempt C — edge-normal Jacobian** (family normals / mm-per-px). Wrong sign:
error grew 22.7 → 30.9 → 37.7 mm and the lock was lost.

**Attempt D — differential probe** (±4 mm, centre measured after each):
the board +x column measures **Jx = (−1.22, −3.37) px/mm** (repeated), but the
+y probe lost the lock on the way back and the full 2 × 2 could not be closed
out before the motion budget was spent.

**What the failures say, with the measurement:**

1. **The projection model and the actual `rel` motion disagree in sign.**
   Projecting a fixed board point through the tool translated +1 mm along the
   board axis gives `(+3.3, +2.8) px/mm`; the measured motion of the same
   square's centre under the same command is `(−1.22, −3.37) px/mm`. Either the
   `rel` axes the app uses or the board rotation used in my projection is
   flipped. A closed loop must not be built until that is resolved.
2. **The aim pixel is not invariant under a pure translation.** A 1.77 mm
   commanded translation moved the aim pixel 5.8 px, so the IK is changing the
   tool axis (the aim is defined by that axis). That adds a term the simple
   pixel servo does not model.
3. **The reference itself is good.** None of the above is a stability problem:
   the 10/10 burst and the 0.7 px scatter stand.

**Recommendation before another closed-loop attempt:** a single-joint jog
experiment (2°) with the cell measured before/after, to identify the true
image Jacobian and the app's board-axis convention, done with the piece off the
board or at ≥80 mm so the arm never crosses the pawn. That is a 10-minute test
and it would make the servo safe; it was not in this task's authorised scope.

---

## 7. Findings for Brian

1. **`live/board.json` and the live board authority disagree by ~15 mm in z**
   (423.77 vs 438.7 mm) and ~15 mm in x/y (−11.5,−37.7 vs −26.7,−29.0).
   Only the live frame reproduces the stated "arm 40 mm above it": tip height
   above the board plane is **39.6 mm** with the live frame and **54.9 mm** with
   `board.json`. The aim pixel computed with the live frame matches the app's
   `/aim-point` to 0.1 px. `board.json` should be refreshed from the current
   marker solve before it is used for height or aim.
2. **With the pawn on e4 the tool axis (aim ray) is over e3**, not e4:
   `/aim-point` reports `aim_board_mm (14.6, −31.6)` and square `e3`, and the
   measured e4 centre is 97 px (≈20 mm) from the aim at that pose. The tip is
   above e4 but the tilted tool axis lands a cell low. That is a real aiming
   error worth its own fix; it is not a detector error.
3. Marker decoding at the grasp pose is the accuracy bottleneck. A 2× upscale
   plus sharpen gets one solid id; ids 17/26 decode to false positives at the
   same size. If piece-present absolute accuracy is required, the options are a
   bigger/clearer marker set, a second camera, or the 4 mm-margin lattice
   extrapolation from decodable markers one cell away (round 1's approach,
   which has its own bias).

---

## 8. Files

| file | what |
|---|---|
| `live/edge_locate.py` | four-edge path: `EdgeSegment`, `EdgeFix`, `refine_quad`, `locate_square_edges`, `SquareGate`; round-1 API unchanged |
| `tests/test_edge_locate.py` | 9 tests: round-1 synthetic + scale/offset + fixture; **new**: synthetic four-edge with piece/jaws, captured piece-present regression, gate hold/jump/lost, four-edge blank |
| `reports/task50_round2_fixture.png` / `.json` | 40 mm e4 frame with the pawn + ten-frame consensus (regression anchor) |
| `reports/task50_edge_locate_round2_20261203.md` | this report |
| `/tmp/task50_round2_annotated.png` | the four edges, centre, aim, 3.90 mm error, method + stability caption (also on the BC-250) |

Run:

```bash
cd /home/brian/robot-arm-sim
MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/test_edge_locate.py
```

---

## 9. Arm motion this session (for the record)

Every leg was a `rel` move printed before sending, dry-run first, then executed;
no 409 and no fault; `gripper` stayed 37.95 throughout (never actuated). The arm
visited the original 40 mm pose, a 45.6 mm raised pose, several ±3–10 mm lateral
legs during the servo attempts, and was restored between attempts. It was homed
at the end (`tip 103.5 mm`, stored home pose). The pawn on e4 was standing
upright and untouched on the final frame; it was never moved and no control
test that needed it moved was run (none was needed).
