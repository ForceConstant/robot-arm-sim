# #47 — Home pose: high, central and board-covering

Date: 2026-12-01. Rig: BC-250 `cachyos`, bridge `:8080`, wrist camera reference,
`assumed_focal_px 800`, 640x480, board 224 x 224 mm.

## What was asked

Brian: home should be high, safe, centred over the board, and see as much of the
board as possible, so one pose serves calibration and watching the opponent's move.

## Finding: "high" and "sees the board" are mutually exclusive on this rig

Measured, not projected. Every number below comes from a real frame decoded by
`chess_sim.fiducials.detect_markers`.

### Jaws-down ladder (aimed at the board centre, tip height stepped)

| requested tip z | camera height | markers decoded | note |
|---|---|---|---|
| 70 mm | 166.1 mm | **4 / 32** | |
| 90 mm | 186.2 mm | **6 / 32** | best coverage found |
| 110 mm | — | — | refused: unreachable, 8.2 deg approach error |
| 130–250 mm | — | — | refused: approach error grows 17 -> 58 deg |

The arm can hold a *vertical* (jaws-down) tool pose only up to about 90 mm above the
board. Above that the orientation cannot be maintained at all — position solves to
< 1.5 mm while the approach error runs to 58 deg. This is a kinematic limit, not a
solver budget: more iterations cannot fix an unreachable orientation.

### High tilted poses (wrist cranked to its limit)

| camera height | tip position | markers |
|---|---|---|
| 179.8 mm | `[-112.9, -57.8, 286.8]` | **0 / 32** |
| 186.2 mm | `[-17.4, -76.6, 295.0]` | **0 / 32** |
| 199.7 mm | `[-114.6, -59.4, 306.6]` | **0 / 32** |
| 205.7 mm | `[-18.3, -78.4, 314.5]` | **0 / 32** |

All four carry `wrist_flex = -103.0` against a limit of `-104.6`: the wrist is pinned
1.6 deg from its stop, the tip swings 60–115 mm off centre, and the board is **not in
view at all**. One further pose (`wrist_flex -103`, tip 176.7 mm) escaped the keep-in
box at x = -121 and spent the whole recovery budget before being refused, so these
poses are not reliably reachable either.

### Field-of-view arithmetic (independent of any solver)

    width_on_board  = 640 * camera_height / 800
    height_on_board = 480 * camera_height / 800

| camera height | field of view | board fraction |
|---|---|---|
| 186 mm (best reachable) | **149 x 112 mm** | 44 % of the area |
| 280 mm | 224 x 168 mm | would just cover the width |

To see the 224 mm board across, the camera needs to be 280 mm above it. The arm
refuses a vertical pose above ~100 mm, and at 280 mm no reachable orientation sees
the board at all. **A whole-board view is not attainable with this lens and mount.**

## Recommendation

Home = **tip 90 mm, jaws down, camera 186 mm** (`e4`-column pose):

- highest pose that still holds a vertical approach (the 110 mm attempt is refused),
- 6/32 markers decoded, 71 px marker edges — plenty for calibration and for tracking
  moves on the two-thirds of the board it can see,
- tip 90 mm clears any standing piece (~45 mm) with margin, so a transit from it
  descends instead of climbing, which is the defect that started this story.

If a whole-board view is genuinely required for opponent moves, the options are a
second camera (board-facing, fixed) or a wider lens — a hardware decision, not a pose.

## Open defect found on the way (not fixed)

`look_at` mode — the API built for camera framing — refuses **every** standoff and
pitch tested (140–240 mm, pitch 0–35 deg, azimuth 0/135/180) with approach errors of
58–88 deg. Position solves to ~1.3 mm each time, so the goal construction is
producing an orientation the arm cannot adopt. This makes "aim the camera there"
uncommandable and is very likely part of why the aim overlay never settles.

## Board-frame caveat (must be resolved before any height claim is final)

Board-relative heights measured from the committed seed (`live/board.json`) and from
the live carried frame disagree by ~25 mm at low height and by ~78 mm at 320 mm tip
height. The discrepancy grows with height, which is the signature of a *rotation*
error between the two frames rather than an offset. Every height in this report is
the live frame's own reading (`/pose`), so the comparisons are internally
consistent — but any statement of the form "the tip is X mm above the board" needs
the frame question settled first.

## Reproduce

    ~/.local/bin/robot-arm-sim python /tmp/coverage_height.py   # jaws-down ladder
    ~/.local/bin/robot-arm-sim python /tmp/coverage_tilt.py     # tilted high poses
    ~/.local/bin/robot-arm-sim python /tmp/best_coverage.py     # annotated still

Sweep of 968 candidate poses (standoff 120–320 mm x pitch 0–60 x azimuth 0–315) ran
through `sim_harness.parallel_map` on the 8 physical cores in 10 min; 35 were
kinematically acceptable, and every one that was actually commanded either saw
nothing or was refused by keep-in. The geometric model agrees with the rig on
reachability but **cannot** be used to predict coverage: it predicted 12 markers
where the camera decoded 5, and 0 % at poses that work.

## Addendum (same day, after the `look_at` fix in #48)

The recommendation above was written before `look_at` worked. With the tool held
perpendicular to the board (#48, commit `9874e97`) the camera can be aimed by intent
instead of by hand-found joints, and that family reaches **higher and sees more** than
the jaws-down `xyz` ladder:

| look_at standoff | markers decoded | tip height | camera |
|---|---|---|---|
| 60 mm (az 180) | 6 / 32 | 62.8 mm | 160.6 mm |
| 80 mm | 7 / 32 | 77.4 mm | 174.0 mm |
| 100 mm | 8 / 32 | 97.0 mm | 194.6 mm |
| **120 mm** | **8 / 32** | **110.2 mm** | **210.0 mm** |

Chosen home (`look_at` centre, standoff 120 mm, azimuth 0):

    shoulder_pan -21.10, shoulder_lift -13.05, elbow_flex 5.41,
    wrist_flex 94.99, wrist_roll 22.24, gripper 38.4   (gripper unchanged)

- **7/32 markers decoded at home**, median marker edge 64.8 px; the old home decoded
  **0/32** - it could not see the board at all.
- Repeatability over 5 return cycles from a displaced pose: tip spread **1.0 / 4.8 / 3.3 mm**
  (x/y/z), max joint error 1.32 deg with a 0.35 deg typical. One cycle was the outlier.
- Tip sits ~110 mm above the board, so a transit from home descends instead of climbing,
  which was the defect that started this story.

Revert is `live/live_config.json.bak-task47-<timestamp>`.

The `frame_pins` digest for `live_config.json` was re-pinned deliberately with
`tools/repin_rig_state.py --why "task47: home pose moved ..."`.
