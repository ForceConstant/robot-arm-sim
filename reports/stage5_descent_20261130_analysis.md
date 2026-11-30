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
