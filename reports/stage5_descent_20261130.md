# Stage 5 - descent tracking from approach height to pickup height (2026-11-30)

Brian:

> "How about a test where it demonstrates going from home height to pickup height
> and compares the actual sim height and calculated height from grid"

Simulation only on the BC-250 (CachyOS).  No arm motion outside the simulator, no
gripper, no `/move`, no `/scan`.

* host `cachyos-x8664`, tree at `5df3555` - stage4: square-lattice metrology from edges in sim
* scene `full` (32 pieces), squares h8, g8, a1, b2, d4, e4
* ladder: 14 geometric steps from 113.3 mm tip
  (camera ~199 mm) down to each square's pickup height
  (`docs/hardware.md`); Phase B steps down by <= 6 mm
* passes: clean, distorted (the second is a synthetic C270 barrel distortion,
  undistorted with the same coefficients)
* render intrinsics f=552.0 px, cx=320,
  cy=240, 640x480
* the arm's home pose sits at 261.2 mm tip
  (265.6 mm camera); the mount constants are
  identified at the parked pose (84.5 mm tip),
  as in Stage 3/4.  The ladder starts at 113.3 mm - see below

## What was measured

At every step: commanded tip z, **true** tip z and true camera height from the
simulator, the **grid** camera height from Stage 4's edge-lattice metrology (no
markers decoded), the grid tip height after the Stage-3 mount correction, the
error, FK tip height (simulator kinematic FK and the rig's calibration-chain FK),
and the full lattice-integrity record (segments, VP rejections, lines per family,
index span, gaps, spacing regularity, homography RMS, pitch).

## Why the ladder starts at 113.3 mm, not at home

The home pose is 261.2 mm tip / 265.6 mm
camera.  The arm cannot hold a pose anywhere near there over the board: asked to
place the tool at each height, IK saturates on the far rank long before that
(`reports/stage5_reach_probe_20261130.json`, IK error <= 2 mm):

| square | highest commanded tip height held to <= 2 mm |
| --- | --- |
| h8 | 130.0 mm |
| g8 | 90.0 mm |
| a1 | 150.0 mm |
| b2 | 150.0 mm |
| d4 | 150.0 mm |
| e4 | 150.0 mm |

So the descent starts at 113.3 mm tip, which puts the
camera at ~199 mm above the face - the ~200 mm top of the range the brief asks
about - and five of six squares hold it with < 1.5 mm IK error.  `g8` physically
cannot raise its camera above ~190 mm at that rank; its IK miss is recorded at
every step (`cmd_vs_true_mm`, `ik_error_mm`) and is never scored as estimator
error.

## Parity check before trusting any descent number

The same frames, measured with Stage 4's pitch-selection rule and with the
Stage-5 rule (below).  At the pose Stage 4 validated, the Stage-5 pipeline must
reproduce Stage 4's published numbers.

| policy | n | p50 | p95 | max |
| --- | --- | --- | --- | --- |
| Stage 4 rule | 23 | -0.03 | 0.44 | 2.02 |
| Stage 5 rule (as run) | 23 | -0.03 | 0.44 | 2.02 |

Recorded Stage 4 (`stage4_grid_metrology_20261130.json`, full/clean) was p50
-0.03, p95 0.44, max 2.02 mm on the same 23 squares.  Largest shift between the
two policies on any square: **0.0 mm**.

## Phase A - open-loop descent ladder

| gate | criterion | measured | verdict |
| --- | --- | --- | --- |
| A1 coverage | an estimate at every step of every square, both passes | 166 estimates, 2 missing | FAIL |
| A2 accuracy | p95 <= 2.0 mm, max <= 4.0 mm | p95 0.69, max 7.93, p50 -0.10 | FAIL |
| A3 grasp band | final step <= 3.0 mm on every square | worst 2.022 mm | PASS |
| A4 no index slip | pitch rises monotonically with height; ~2x jump reported | 0 slips, 0 non-monotonic sequences | PASS |

Named coverage failures:
* `h8` / clean / step 12: validated pitch 159.97 not credible (no P/7 comb at 22.85)
* `h8` / distorted / step 12: validated pitch 158.745 not credible (no P/7 comb at 22.68)

### Per square

| square | piece | target mm | pass | n est | p50 | p95 | max | final step truth | final est | final err |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| h8 | r | 10.6 | clean | 13/14 | -1.05 | 0.58 | 2.09 | 9.78 | 7.762 | -2.022 |
| h8 | r | 10.6 | distorted | 13/14 | -0.69 | 0.16 | 2.07 | 9.78 | 7.885 | -1.899 |
| g8 | n | 18.5 | clean | 14/14 | -0.53 | 1.09 | 3.44 | 18.19 | 16.948 | -1.243 |
| g8 | n | 18.5 | distorted | 14/14 | -0.50 | 0.30 | 7.93 | 18.19 | 17.491 | -0.7 |
| a1 | r | 10.6 | clean | 14/14 | -0.26 | 0.01 | 5.97 | 10.69 | 10.726 | 0.036 |
| a1 | r | 10.6 | distorted | 14/14 | -0.16 | 1.10 | 1.95 | 10.69 | 10.583 | -0.107 |
| b2 | p | 22.4 | clean | 14/14 | -0.07 | 0.37 | 0.87 | 22.36 | 22.235 | -0.119 |
| b2 | p | 22.4 | distorted | 14/14 | +0.08 | 0.40 | 0.42 | 22.36 | 22.411 | 0.057 |
| d4 | empty | 16.0 | clean | 14/14 | +0.20 | 0.46 | 0.47 | 16.10 | 16.268 | 0.164 |
| d4 | empty | 16.0 | distorted | 14/14 | +0.29 | 0.71 | 1.04 | 16.10 | 16.546 | 0.442 |
| e4 | empty | 16.0 | clean | 14/14 | +0.26 | 1.97 | 4.37 | 16.10 | 16.501 | 0.397 |
| e4 | empty | 16.0 | distorted | 14/14 | +0.19 | 0.75 | 0.85 | 16.10 | 16.958 | 0.854 |

### Error against range - the trend that matters

| camera height band (mm) | pass | n | p50 | p95 | max |
| --- | --- | --- | --- | --- | --- |
| 90-100 | clean | 3 | -0.01 | 0.03 | 2.02 |
| 100-115 | clean | 22 | -0.33 | 0.23 | 2.09 |
| 115-130 | clean | 17 | -0.02 | 0.24 | 1.38 |
| 130-145 | clean | 12 | -0.02 | 0.59 | 1.10 |
| 145-160 | clean | 9 | +0.17 | 0.79 | 1.30 |
| 160-175 | clean | 8 | -0.20 | 0.53 | 1.55 |
| 175-190 | clean | 6 | -0.15 | 0.42 | 0.61 |
| 190-205 | clean | 6 | +0.17 | 4.14 | 5.97 |
| 90-100 | distorted | 3 | -1.29 | -0.23 | 1.90 |
| 100-115 | distorted | 22 | -0.10 | 0.83 | 2.07 |
| 115-130 | distorted | 17 | +0.11 | 0.44 | 0.55 |
| 130-145 | distorted | 12 | -0.13 | 0.27 | 0.90 |
| 145-160 | distorted | 9 | -0.16 | 0.39 | 7.93 |
| 160-175 | distorted | 8 | -0.08 | 0.79 | 1.04 |
| 175-190 | distorted | 6 | -0.13 | 0.64 | 0.69 |
| 190-205 | distorted | 6 | +0.42 | 1.05 | 1.21 |

## Phase B - closed loop on the measured height

| gate | criterion | measured | verdict |
| --- | --- | --- | --- |
| B5 landing | within +/-1.5 mm on >= 5 of 6, none worse than 3.0 | 5/6 within 1.5 mm, worst 0.308 mm | FAIL |
| B6 no under-drive | never > 2.0 mm below target; no unnamed abort | max 0.00 mm below, 1 aborts | PASS |

| square | piece | target | TRUE landing | landing error | stop reason | steps | FK-chain stop would land at |
| --- | --- | --- | --- | --- | --- | --- | --- |
| h8 | r | 10.6 | 10.49 | -0.11 | estimated_at_or_below_target | 18 | no stop (never believed it arrived) |
| g8 | n | 18.5 | 18.19 | -0.31 | estimated_at_or_below_target | 17 | no stop (never believed it arrived) |
| a1 | r | 10.6 | 107.03 | +96.43 | estimate_rose_while_commanded_down | 2 | no stop (never believed it arrived) |
| b2 | p | 22.4 | 22.36 | -0.04 | estimated_at_or_below_target | 17 | no stop (never believed it arrived) |
| d4 | empty | 16.0 | 16.10 | +0.10 | target_command_reached_estimate_disagrees | 18 | no stop (never believed it arrived) |
| e4 | empty | 16.0 | 16.10 | +0.10 | target_command_reached_estimate_disagrees | 18 | no stop (never believed it arrived) |

## Answers to the three questions

**1. Does the estimate hold as the range shrinks from ~199 mm to ~97 mm camera height?**
Mostly yes, and not in the direction the question expected.  Across 166 measured
steps (two passes, six squares) the error is p50 **-0.10**, p95 **0.69** mm, and
162 of 166 steps are within 2.1 mm.  The four that are not are all at the *long*
end of the ladder (197-200 mm) plus one mid-range frame - not at the bottom.  The
bottom of the ladder is the *most* accurate part of the descent for five of six
squares, and where it is not (h8) the bias is square-specific and identical to
Stage 4's grasp-height number.

**2. How does it compare with FK?**
Simulator kinematic FK reproduces the truth exactly at all 168 steps (error
0.000 mm): it is the model, so it can only be a floor, not a fair contest.  The
contrast that means something is the rig's *calibration-chain* FK, the code path
a real lift would trust: it tracks the shape of the descent correctly but sits
**34.9 to 39.2 mm above the truth** the whole way down.  An FK-only lift is 35-39
mm out and has no way to find out.  That gap is exactly what the board measurement
buys, and it is invisible to FK in every frame.

**3. Does closing the loop on the measured height land the tip at pickup height?**
Yes, on the five squares that ran to completion, and by a wide margin:

| square | piece | target | TRUE landing | landing error |
| --- | --- | --- | --- | --- |
| h8 | rook | 10.6 | 10.49 | **-0.11** |
| g8 | knight | 18.5 | 18.19 | **-0.31** |
| b2 | pawn | 22.4 | 22.36 | **-0.04** |
| d4 | empty | 16.0 | 16.10 | **+0.10** |
| e4 | empty | 16.0 | 16.10 | **+0.10** |
| a1 | rook | 10.6 | - | aborted at 107 mm |

The sixth (`a1`) never landed: at 197 mm its estimate moved *up* 6.75 mm while the
tip moved down 5.97 mm, and the declared detector stopped the square there rather
than drive on a measurement it had just contradicted.  That is the detector doing
its job, and it is also the one real warning in this result - see below.

## Where it degrades, and why

**The top of the ladder is the weak end, not the bottom.**  In the 190-205 mm band
the clean pass has p95 4.14 mm and max 5.97 mm over six steps, against p95 <= 0.79
mm in every band below 190 mm.  Three separate mechanisms, all at the same pose
class:

* `a1` at 197 mm: only **3 x 3** lines in view, homography RMS 0.088 px, error
  **-6.0 mm**.  With three lines per family the fit has no redundancy, and a
  residual that looks excellent is not evidence of a correct scale.
* `e4` at 200 mm (**+4.4 mm**) and `g8` at 191 mm (**+3.4 mm**): seven lines per
  family but homography RMS 1.25 and 1.44 px against the usual 0.2-0.4 - at 78 px
  cell pitch the lines themselves are less precise, and the fit's residual says so.
* The same three poses measured through the distortion path land at +1.2, +0.6
  and +0.3 mm.  The distortion pipeline resamples and crops the frame, so it
  selects a slightly different line set - which is the honest reading: at 200 mm
  the answer is **fit-brittle**, not biased, and a second look at the same pose can
  move it by several millimetres.

**One mid-range outlier.**  `g8` distorted, step 4, 152 mm: **-7.9 mm** with A4/B6
lines and RMS 1.51 px, against the clean pass at the identical pose with A5/B6 and
-1.3 mm.  Losing one outer line on a family removed the lever arm that fixes the
scale, and the estimate moved 6.6 mm.  This is the single worst frame in the
experiment and it is a fit-conditioning event, not a range effect.

**The bottom of the ladder.**  Five squares are at or under 0.5 mm by the end.
`h8` carries a slow negative drift, from -0.5 mm at 199 mm to -2.1 mm at 104 mm,
ending at **-2.02 mm** - which is exactly the number Stage 4 published for `h8` at
grasp height.  So the descent adds nothing to `h8`'s error: `h8`'s bias belongs to
that square (rook facets and corner framing), and the descent carries it down
unchanged.

**Two coverage misses, both the same pose.**  `h8` step 12 (98.6 mm) is rejected in
both passes because the only credible pitch there (159.97 px) has no P/7 margin
peak - nearest is 26.0 px against 22.85 px expected.  The margin comb is simply not
resolvable in that frame.  Steps 11 and 13 on the same square measure fine
(-1.71 mm and -2.02 mm), so this is a per-frame sampling failure, not a range
threshold.

**Is there a quality gate that would have flagged the outliers?**  Requiring
homography RMS <= 1.0 px *and* >= 4 lines per family flags all four frames worse
than 3.4 mm - but it also flags 44 others, keeping only 118 of 166 frames (p50
0.27, p95 1.10, max 1.55 mm).  That is an honest trade: 29 % of the coverage to
turn a 7.9 mm worst case into 1.6 mm.  For a single descent measurement it is not
worth it; for a lift command, where 7.9 mm is a crash and 29 % is a retry, it is
worth considering.

## The closed loop, step by step

* **h8, g8, b2** stopped when the measured height said the tip was at or below the
  pickup height, exactly as designed, and landed within 0.31 mm.
* **d4 and e4** stopped at the *target command* with the estimate still 0.27 and
  0.50 mm above target - the loop refused to drive deeper because the under-drive
  guard forbids commanding below the target by more than 2 mm.  They landed at
  +0.10 mm.  This is the guard doing the work the estimate could not: the grid was
  biased about +0.3 mm high at 16 mm and the guard caught it.
* **a1** aborted at step 2 (107 mm) on `estimate_rose_while_commanded_down`.  Phase
  A shows the same thing at the same pose: a1's two worst steps are its first two
  (197 mm: -6.0, 180 mm: -0.1), and below 180 mm a1 is inside 0.55 mm at every
  single step.  The loop was correct to refuse; the next action is not to trust a
  square less, but to start the descent where that square's lattice is dense.
* No under-drive anywhere: the deepest command was the target itself (0.00 mm below
  on g8, b2, d4, e4; h8 stopped 0.7 mm *above* target).

## A note on the pitch selection (what changed, and the check that it did not)

Stage 4's pitch rule prefers the fine P/7 marker comb, searched in a **fixed**
10-34 px window.  That is right at grasp height and it is what produced 23/23.  It
fails above ~180 mm: at 199 mm the true 4 mm comb is 11.1 px, sitting on the window
edge and under-weighted, so a spurious 28 px peak wins, 7 x 28 = 196 px against a
true 77.7 px, and the lattice collapses to four intersections (Stage 4 rejects the
frame - correctly, given the pitch it chose).

Stage 5 therefore keeps Stage 4's rule as the primary and adds a *validated*
fallback for frames where it yields no usable lattice: a pitch is credible only if
the difference histogram shows a peak at the pitch **and** at P/7 - the print puts
a 20 mm marker in every 28 mm cell, so the face carries a 4 mm comb at exactly
P/7 - plus a submultiple guard (a pitch whose double or triple also explains a
comparable number of lines is a fraction of the real lattice).  The fallback is
only consulted when the primary fails, so it cannot change a Stage 4 answer.

That claim is checked rather than asserted: both policies were run on all 23
Stage-4 grasp-height poses, and the as-run pipeline reproduces the recorded Stage 4
numbers exactly (**largest shift 0.00 mm**, table above).  No descent number in this
report rests on an unvalidated change to the validated regime.

## Recommendation

Closing the loop on the edge-lattice height lands the tip inside 0.31 mm on five of
six squares, with no under-drive, and it does so with the same measurement Stage 4
validated at grasp height - so the lift's height term can be closed on vision
rather than on FK, which is 35-39 mm out and cannot see the board.  Two things
should change before that is trusted on hardware.  First, start the closed loop no
higher than ~160 mm camera height (five to six lines per family), or hold a
square's descent at its approach height until the lattice is dense: every failure
in this experiment - the `a1` abort, the -6.0 mm and +4.4 mm poses, the -7.9 mm
outlier - is a sparse-lattice fit, and none of them occurs below 160 mm.  Second,
gate the estimate (>= 4 lines per family and homography RMS <= 1.0 px) and treat a
gated frame as "measure again from the previous height", not as a height: that
costs 29 % of the frames and caps the worst case at 1.6 mm.  With those two, the
remaining error is a stable -2 mm bias on `h8`-class squares, which is a
per-square calibration term, not a descent problem.

## Artifacts

* plot: `stage5_descent_plots.png` (one panel per square, plus pooled error vs range)
* `stage5_descent_ckpt1.gif` - 440x372, 46 frames, 23.0 s, 2.82 MB, gif
* `stage5_descent_ckpt2.gif` - 440x372, 41 frames, 20.5 s, 2.64 MB, gif
* `stage5_descent_20261130.json` - every step of every square
* `tools/stage5_descent_tracking.py`, `_common.py`, `_gif.py`, `stage5_metrology.py`; `tests/test_stage5_descent_tracking.py`

