# Task 61 — dual finger-laser aim-ray calibration (live)

Date: 2026-12-19. Source: `reports/task61_dual_laser_aim_fit_20261219.json`.

## Method

- Sweep over 10 poses with the two test-finger lasers on:
  - home (z ≈ 99 mm), d5 at z 85, home column at z 85 and z 28, c4/d3/f3
    at z 85, c4/d3/f3 at z ≈ 60.
- At each pose: capture RGB, solve the printed ChArUco face with `Board.solve`
  (≥2 markers), detect both red laser lobes by weighted 2-means on the red mask,
  average the two spots **in board mm** through the same-frame PnP plane
  (`P_mid` saved per pose).
- Fit one fixed camera-frame line to those points with 4 parameters: 2 lateral
  origin offsets + 2 direction tilts relative to the tool-axis camera ray.
  Convert the line to the tool frame for `live/aim_ray.json`.

## Fit

| quantity | old single-laser ray | new dual-laser ray |
|---|---|---|
| perpendicular RMS over these 10 poses | 9.50 mm | **1.41 mm** |
| board-plane residual range | 6.6–14.1 mm | **0.13–2.48 mm** |
| origin_tool_mm | `[-12.694, -2.189, 0.0]` | `[-5.627, 4.511, 0.0]` |
| direction_tool | `[0.11981, 0.04612, -0.99172]` | `[0.04747, -0.02959, -0.99843]` |
| tilt from tool axis | 7.4 deg | 3.21 deg |
| lateral offsets | — | 4.90, 5.30 mm |

Leave-one-out on the 10 poses: 0.2–4.66 mm (median ~1.6 mm); the largest
(4.66 mm) is the single low-height pose (`homecol_z28`). The data include 3
independent squares (c4, d3, f3) at two heights, plus home/d5.

## Applied and verified

- Wrote `live/aim_ray.json` from the fit; restarted `robot-live` on BC-250.
- `/aim-point` now reports `aim_ray: calibrated` with the new ray.
- Home check after restart: laser midpoint board `(16.39, -17.00)` mm vs
  `/aim-point aim_board_mm (16.2, -19.1)` mm → **2.11 mm**.
- Held-out pose (not in fit) c4 z70: laser midpoint `(-35.3, -12.91)` mm vs
  aim `(-33.8, -11.8)` mm → **1.86 mm** (4 markers, PnP rms 0.94 px).

## Files

- `reports/task61_aim_calib_20261219.json` — all sweep entries + leg log.
- `reports/task61_aim_calib_20261219_frames/` — raw frames on BC-250.
- `reports/task61_dual_laser_aim_fit_20261219.json` — fit + residuals + LOO.
- `reports/task61_aim_ray_before_20261219.json` — previous single-laser ray.
- `live/aim_ray.json` — new calibrated ray.

Note: the new ray is calibrated for the test fingers with the dual lasers at
the current mount. The tactical/production fingers remain unchanged and do not
use lasers; delete `live/aim_ray.json` to revert to the pure tool axis.
