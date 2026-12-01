# #26 spot-check — does the edge lattice give a height where markers do not?

2026-11-30. Sim, capture path (`tools/review_film.py`: `wrist_landscape`,
fovy 35.6995, real board from `live/board.json`, populated board). Ground truth is
the simulator's camera height above the printed plane — exact by construction, so
unlike #26 on the rig this measures a **true** error, not agreement.

Question: #3 showed h1, a8, b2 and g8 have 0-1 detectable markers at grasp height.
Does the 28 mm lattice still produce a height there?

## Overall

**29 / 36 poses measured. |error| median 0.25 mm, p95 0.76 mm, max 1.64 mm.**

| square | measured | median | max | markers at grasp height |
|---|---|---|---|---|
| h1 | 6/6 | 0.46 | 0.84 | 0 |
| a8 | 4/6 | 0.15 | 1.64 | 0 |
| b2 | 6/6 | 0.21 | 0.50 | 1 (was 0) |
| **g8** | **1/6** | 0.76 | 0.76 | 0 |
| e4 | 6/6 | 0.25 | 0.63 | 2 |
| d4 | 6/6 | 0.07 | 0.57 | 2 |

## The marker-absent poses specifically

14 poses had **zero** markers. The lattice produced a height on **7** of them.

| square | tip | camera height | lattice error |
|---|---|---|---|
| h1 | 35 | 121.5 mm | **-0.57 mm** |
| h1 | 12 | 98.3 mm | **-0.10 mm** |
| a8 | 90 | 177.1 mm | -1.64 mm |
| a8 | 35 | 124.4 mm | **-0.29 mm** |
| a8 | 20 | 116.8 mm | **-0.02 mm** |
| a8 | 12 | 111.1 mm | **-0.02 mm** |
| b2 | 12 | 98.5 mm | **0.18 mm** |
| a8 | 120 | 215.8 mm | no answer — "lattice too small: 4 intersections (<6)" |
| a8 | 60 | 141.7 mm | no answer — "homography only 4 inliers" |
| g8 | 90 | 103.0 mm | no answer — non_orthogonal_pair (\|cos\| 0.515) |
| g8 | 60 | 70.6 mm | no answer — non_orthogonal_pair (\|cos\| 0.567) |
| g8 | 35 | 71.4 mm | no answer — "lattice too small: 4 intersections" |
| g8 | 20 | 50.4 mm | no answer — non_orthogonal_pair (\|cos\| 0.197) |
| g8 | 12 | 39.8 mm | no answer — non_orthogonal_pair (\|cos\| 0.121) |

## Reading

**Yes — the lattice covers the squares the markers cannot.** At h1 and a8, where
the marker solve has nothing to work with, it returns heights good to 0.02-1.64 mm.
At b2 with 0 markers it is 0.18 mm. That is the answer to the question: the missing
markers are not the obstacle; the printed squares carry the measurement.

Two failure regimes remain, both geometric, neither about occlusion:

1. **Too far** (a8 @ 120 mm camera height 215 mm): only 4 lattice intersections
   land in frame — fewer than the 6 the method needs.
2. **Too close / too oblique** (every g8 pose below 120, camera 40-103 mm): the two
   vanishing-point families come out nearly parallel (`non_orthogonal_pair`,
   \|cos\| 0.12-0.57) and the rectification is degenerate. g8's camera is very low
   here because the arm reaches the corner by folding, not by standing over it.

Both are addressable (lower `min_points` with a confidence term; pick the VP pair
from a prior board pose rather than from the frame alone). Neither was attempted —
this is a measurement, not a fix.

## Against #26 on the rig

#26 measured the same estimator on real frames: lattice on 60.8% of frames, corner
squares median \|Δ\| 5.24 mm, h1 median 13.9 mm. In sim the same estimator is
0.25 mm overall and 0.46 mm at h1.

So the method is not the problem. The gap between sim and rig — focus, distortion,
lighting, the real lens — is **#29** (re-baseline calibration), which is the next
task in the queue.

## Scope

Measurement only. No deploy, no restart of `robot-live`, no change to `live/app.py`,
no gripper, no motion, no push. Sim renders on the BC-250, committed locally.
