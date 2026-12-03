# Task 50 — close-range square localisation from the board's grid lines

**Date:** 2026-12-03 · **Rig:** BC-250 `cachyos`, robot-arm-sim, wrist camera
**Scope:** measurement module + tests + this report. No app change, no deploy, no
gripper actuation, `robot-live.service` not restarted.

---

## 1. Verdict

At **23–41 mm of tool height** the edge method measures a square centre to a
**median 1.5 mm**, p90 2.4 mm, with **one repeatable bias of about
(−0.9, +0.9) mm in board axes**. The random part inside a pose is only
**0.2–0.3 mm**, so a one-time bias correction would put it at **≈0.4 mm**.

That is **good enough to confirm the multi-millimetre aim error that started
this task** (the 3.9 mm correction that "reported 2.28 → 0.95 mm" on a carried
plane), and after bias correction it would be good enough for ~1 mm.

It is **not** good enough to be the only witness at grasp height yet:

* at **57–58 mm** only 1 of 6 frames closed a lattice at the d4 pose, and at the
  e4 pose 2 of 5 frames returned a **silently wrong** answer (9.4 mm, at
  confidence 0.81–0.88);
* at the **23 mm waist with the pawn** there is no marker reference at all, and
  the margin-width scale there reads **25 % low** (0.164 vs ~0.20–0.22 mm/px),
  because the pawn and jaws blur the 4 mm margin into its surroundings.

On the grasp frame the measured aim offset is **10.2 px ≈ 1.7 mm** (module
scale) or **≈2.2 mm** (geometry-corrected) from the square centre — i.e. the
carried-plane readout's "0.95 mm" is about 1 mm optimistic at that pose.

---

## 2. What is actually visible at close range

Measured on the frames captured for this task (`Board.rectify` then
`fiducials.detect_markers` / `edge_locate.detect_bands`). "margin" is the
median width of the detected bright strips, "mid-grey %" is the fraction of
pixels between 90 and 200 — the print is bimodal (26/236), so that is
jaws + piece + shadow.

| tool height | square | markers | cell px | margin px | contrast | strips A/B | mid-grey % |
|---|---|---|---|---|---|---|---|
| 23.4 mm | e4 **with pawn** | **0** | — | 24.0 | 98 | 4 / 5 | 23.6 |
| 25.3 mm | e4 **with pawn** | **0** | — | 24.3 | 88 | 5 / 4 | 30.6 |
| 24.3 mm | d4 empty | **3** | 164.6 | 24.8 | 93 | 4 / 5 | 26.7 |
| 30.3 mm | d4 empty | 4 | 161.6 | 23.7 | 83 | 4 / 5 | 42.9 |
| 41.3 mm | d4 empty | 4 | 138.9 | 21.1 | 99 | 4 / 5 | 36.1 |
| 58.3 mm | d4 empty | 3 | 128.1 | 22.1 | 109 | 7 / 6 | 38.9 |
| 57.0 mm | e4 **with pawn** | 3 | 113.7 | 21.1 | 131 | 4 / 7 | 28.8 |

Two things fall out of that table:

* **The markers are lost to the piece, not to the height.** At 23–25 mm the
  piece covers its own marker (0 decoded); at 24.3 mm, one cell away and at the
  same height, three markers decode. The "no markers at grasp height" problem
  is an occlusion problem.
* **The lattice is everywhere.** 4–7 strips per family, contrast 83–131 grey
  levels, and 3.9–5.6 cells across the 640 px width. The lattice survives at
  every height measured, including the waist where the markers do not.

Line width in px: the 4 mm margin is **23 px** at 30 mm, **21 px** at 41 mm,
**16 px** at 57 mm (validated against the marker scale on frames where both
exist), and the *measured* width at the waist (24.5 px) is inflated by blur —
see failure mode 5.

---

## 3. Method

`live/edge_locate.py`, no board pose required:

1. **Hough segments** propose strip edges.
2. Each segment gives a **1-D perpendicular profile** at ~36 stations along it.
   A **line filter** (bright of width *w* flanked by dark of width *w*, for
   *w* = 10…31 px) is evaluated on the profile; its peak is the strip centre,
   subpixel by a parabola on the response. The median over stations is that
   segment's answer.
3. Segments are grouped by **collinearity in point space** (a 2° angle error at
   300 px of lever is 10 px of rho, which splits one strip into clusters).
4. Detections of the same strip are **merged** (6°, 40 px); strips are never
   closer than 24 mm.
5. The square is the one **bracketed by the innermost strip pair on each side**
   whose gap is 4.5–9 margin widths. Corners are the line intersections, the
   centre is the **intersection of the diagonals**.
6. Scale comes from the **4 mm printed margin width**.

Why the centre is unbiased: a light cell's margins are at ±12 mm, a dark cell's
bracketing margins are at ±16 mm. Both pairs are concentric with the cell, so
the midpoint is the cell centre whichever colour the cell is, even though the
quad is 24 mm or 32 mm across.

API:

```python
lines = el.detect_bands(gray)              # list[BandLine]
fix   = el.locate_square(gray, aim_uv, lines)   # SquareFix | None
fix.centre_px, fix.corners_px, fix.mm_per_px
fix.offset_mm(uv)                          # aim -> centre, mm
el.aim_offset_mm(gray, aim_uv, tip_uv)     # dict for a console/readout
```

---

## 4. Accuracy against the markers (ground truth)

Ground truth is the marker plane only: ≥2 decoded tags → PnP → project the
square centre. The mm conversion uses that pose's own local Jacobian, so the
module's scale estimate is scored separately instead of being baked into the
error. The test point is deliberately **inside the cell but off its centre**
(22 % / 18 % of a cell), so cell selection is tested too.

| pose | ref frames | fixes | error mm (min–max) | median | scale / marker |
|---|---|---|---|---|---|
| d4 @ 24.3 mm | 6 | 6 | 0.78 – 1.69 | 1.53 | 0.166 / 0.161 |
| d4 @ 30.3 mm | 6 | 6 | 1.38 – 1.83 | 1.55 | 0.164 / 0.164 |
| d4 @ 41.3 mm | 6 | 6 | 0.73 – 1.17 | 0.84 | 0.181 / 0.174 |
| d4 @ 58.3 mm | 6 | 1 | 0.63 | 0.63 | 0.197 / 0.190 |
| e4 @ 57.0 mm | 5 | 3 | 2.44, 9.41, 9.36 | — | 0.206 / 0.195 |

Overall: **22/34 reference frames produced a fix**; median **1.46 mm**,
p90 2.38 mm, max 9.41 mm.

**The error is mostly a bias, not noise.** Per-pose mean signed error:

| pose | bias (board x, y) mm | scatter (sd) mm |
|---|---|---|
| d4 @ 24.3 | (−0.83, +1.02) | 0.22, 0.44 |
| d4 @ 30.3 | (−1.06, +1.18) | 0.24, 0.19 |
| d4 @ 41.3 | (−0.77, +0.41) | 0.19, 0.30 |

A per-rig offset of about (+0.9, −0.9) mm would leave **0.2–0.5 mm**. The bias
is the signature of a mixed estimator: on some sides the filter locks the
marker's black border (≈0.7 mm inside the margin centre) instead of the margin,
which shifts the quad but keeps it rigid, so it repeats frame to frame.

---

## 5. Failure modes, with evidence

1. **The piece occludes its own fiducials.** 23.4 mm with the pawn: 0 markers;
   24.3 mm over an empty square: 3 markers. Same optics, same height, one cell
   apart. This is the mechanism behind the carried-plane readout, confirmed.
2. **Marker border vs margin.** Each cell boundary shows a 4 mm bright margin
   *and*, 13–24 px away, the ArUco marker's ~3.3 mm black border. A step-pair
   estimator answers both (measured: two detections per boundary, 13–24 px
   apart). Before the polarity-selective filter, this alone moved one pose from
   1.4 mm to 9 mm. The fix is in the module (line filter), not a threshold.
3. **Silent cell-selection flip (the serious one).** At the e4/57 mm pose, two
   frames return a centre **9.4 mm** off with **confidence 0.81 and 0.88** —
   higher than a good frame at another pose (0.69). The confidence score does
   not catch it, so a consumer must not treat "ok" as "verified". Cause is
   consistent with a bracket built from lines on the wrong side of the aim
   (the quad spans ~1.3 cells).
4. **Jaws in the measured region.** The mid-grey fraction jumps from 23.6 % at
   the waist to 42.9 % at 30 mm as the prongs enter the field. On the grasp
   frame the direct bracket at the aim point **fails** ("no closed lattice")
   and only a ±14 px retry finds the cell; the annotation shows the lower prong
   crossing one side of the square being measured. This is a real coverage
   limit, not a tuning issue.
5. **Scale from the margin width degrades with blur.** Where markers exist the
   scale agrees to 2–6 % (0.164 vs 0.164 at 30 mm; 0.206 vs 0.195 at 57 mm).
   At the 23 mm waist with the pawn and jaws the chosen strips measure 24.5 px
   for a 4 mm margin whose geometry says 18–19 px — **25 % high, so the mm
   readout there is 25 % low**. The px offset is reliable; the mm conversion at
   the waist is not.
6. **Glare.** 15 % of pixels sit at ≥250 (p99 = 254). Glare patches add bright
   area, which inflates the equivalent-width estimate (failure 5) and can
   produce a strip where the print has none. Polarity + width gating rejects
   most of it; a glare-trimmed exposure or a laser mask would be the next step.
7. **Motion blur: not tested.** Every burst was captured at rest (joints
   bit-identical across the burst), so there is no evidence either way. A 4 mm
   margin is 23 px at 30 mm; at the 21 deg/s transit speed used here that is
   ~0.6 px of smear in a 30 ms exposure, so blur is unlikely to dominate — but
   it is unmeasured and should not be assumed benign.

---

## 6. Deliverables

| file | what |
|---|---|
| `live/edge_locate.py` | detector + `SquareFix` + `aim_offset_mm` |
| `tests/test_edge_locate.py` | synthetic known-answer board, scale/offset/linearity, captured-frame regression, blank-frame case — **4 passed** |
| `reports/task50_fixture.png` / `.json` | 30.3 mm d4 frame + its marker-derived centre for the regression |
| `reports/task50_annotated.png` (also `/tmp/task50_annotated.png`) | grasp frame: detected centre, aim point, tip pixel, offset |
| this report | method, numbers, failure modes |

Run:

```bash
cd /home/brian/robot-arm-sim
MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/test_edge_locate.py
```

The annotated frame uses the app's own aim readout for that exact pose
(`aim_pixel 235.84, 263.34`, `tip_pixel 311.97, 261.83`, joints
−15.3/2.51/25.71/67.12/6.95/37.95, tip 22.6 mm), in the rotated stream's
coordinates.

---

## 7. What I would do next (not done, needs a decision)

1. **Calibrate the bias** with a one-time 20-frame sweep at 30–41 mm: it is
   repeatable to 0.2 mm, so a stored offset would take the method to ~0.5 mm.
2. **Make the margin/border choice explicit** by classifying each strip side
   (wide dark run = cell, narrow = marker border). That should remove the bias
   at the source instead of calibrating it out.
3. **Gate on agreement**: two independent brackets (innermost pair and the
   pair one strip out) must agree within 1 mm, which would have caught the
   9.4 mm h57 flip.
4. **Re-test 57–60 mm** after that; today that height is not reliable, so the
   method should be used at 23–41 mm and fall back to the carried plane above
   it.

---

## 8. Arm motion this session (for the record)

All legs were `rel` moves printed before sending, dry-run first, then executed;
no 409, no fault, `gripper` stayed at 37.95 throughout (never actuated), and
the arm was homed at the end (stored home pose, tip 103.5 mm). Heights visited
over e4 (with the pawn) and d4 (empty): 23.4, 25.3, 28, 30, 39, 41, 57, 58 mm.
The pawn on e4 was never touched; the only grasp-height pose was the original
one the arm was already parked in.
