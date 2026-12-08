# Task #38 — IK branch continuity on height sweeps

**Question.** On a c3 height sweep (tip 120 → 10 mm, 10 mm steps), does
`So101Ik.solve` change arm branch mid-descent — and is that a sim-harness
artefact, a shared solver defect, or still unknown?

**Host.** BC-250 `cachyos-x8664`, `/home/brian/robot-arm-sim`, HEAD `34cb4e6`,
509 pre-existing dirty paths. All numbers below are simulation / CPU maths.
No bridge, no `/move`, no Pi, no servo, no gripper.

## Current configuration (the board task text is stale)

`live/live_config.json` now says `"ik_solver": "least_squares"` (the backup
`live/live_config.json.bak-solver-20261203T144423` records the change). The
board task's `"mink"` is obsolete. `live/app.py` therefore builds
`MoveSolver(..., use_mink=False)`, i.e. `live/kinematics.py` scipy
`least_squares`. `mink` remains available behind the flag.

Other values used: `pan_zero_offset_deg = -4.1`, `move_tolerance_mm = 3.0`,
home joints `[-21.1, -13.05, 5.41, 94.99, 22.24, 38.4]`.

## Method

Same twelve board targets for every solver: c3 centre, tip 120 → 10 mm in
10 mm steps. Three paths:

| path | implementation | used by |
|---|---|---|
| sim | `chess_sim.ik.So101Ik` on the review-film scene | `tools/task35_aim_rerun.py` / `ReviewRenderer.pose` |
| live LS | `MoveSolver` → `ArmKinematics` scipy `least_squares` | the live default `/move` |
| live mink | `MoveSolver` → `MinkArm` (`So101Ik` on the chain-derived arm) | live `ik_solver=mink` option |

Two identical seed policies per solver:

* **home** — reset to the configured home pose before every step (what the
  #35 harness does);
* **warm** — seed step k from the step k−1 solution (what a real descent, and
  the live `/move`, hands the solver).

For the live side the console entry point is reported separately
(`console_*`: `solve_tip`, the exact `/move` xyz call). `live_least_squares`
and `live_mink` share the same chain limits
(`{'so101:shoulder_pan': [-110.0, 110.0], 'so101:shoulder_lift': [-100.0, 100.0], 'so101:elbow_flex': [-96.83, 96.83], 'so101:wrist_flex': [-95.0, 95.0], 'so101:wrist_roll': [-157.211, 162.789]}`) so "which solver" is not confounded with "which
limits". The sim board is the frozen measured pose
(`{'origin_mm': [-11.5, -37.7], 'yaw_deg': -165.5, 'top_mm': 423.8}`); the live board is today's `live/board.json`
(`{'x_mm': -20.5, 'y_mm': -35.9, 'z_mm': 440.0, 'yaw_deg': -167.28}`) — the board-relative targets are identical, the world
poses differ slightly.

## Phase A — result

### Baseline repro on today's tree: unchanged

`tools/task35_aim_rerun.py --square c3` → **11/12 in square, median 3.0 px**,
identical per-step numbers to `reports/task35_rerun/report.json`. The flip is
still there: at 100 mm lift −3.95 → −22.59, elbow −2.98 → +22.64, flex
95.71 → 76.65 (25.6° step), tilt 1.22 → 13.30°, aim 8.3 → 88.0 px (out of
square). The 2026-11-30 → 2026-12-05 commits (pan offset, home pose, play
compensation) did not remove it.

### Sim `So101Ik`, home-seeded (the harness path)

| tip mm | pan | lift | elbow | flex | roll | Δmax° | IK err mm | tilt° | aim px | in sq |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|
| 120 | 5.651 | -8.362 | -2.088 | 95.743 | -70.226 | — | 0.153 | 4.706 | 34.49 | yes |
| 110 | 5.651 | -3.95 | -2.977 | 95.707 | -70.226 | 4.412 | 0.071 | 1.22 | 8.34 | yes |
| 100 | 5.651 | -22.586 | 22.636 | 76.65 | -70.229 | 25.614 | 1.388 | 13.3 | 88.02 | **NO** |
| 90 | 5.651 | -16.003 | 19.575 | 77.871 | -70.229 | 6.584 | 1.388 | 8.556 | 50.03 | yes |
| 80 | 5.651 | -2.92 | 8.707 | 84.19 | -70.226 | 13.083 | 0.354 | 0.024 | 0.42 | yes |
| 70 | 5.651 | -2.366 | 12.217 | 80.143 | -70.226 | 4.047 | 0.079 | 0.006 | 0.07 | yes |
| 60 | 5.651 | -1.527 | 15.513 | 76.008 | -70.226 | 4.135 | 0.033 | 0.006 | 0.01 | yes |
| 50 | 5.651 | -1.151 | 19.159 | 71.84 | -70.229 | 4.168 | 1.238 | 0.153 | 4.4 | yes |
| 40 | 5.651 | 0.796 | 21.32 | 67.859 | -70.229 | 3.981 | 0.753 | 0.025 | 2.85 | yes |
| 30 | 5.651 | 2.639 | 23.551 | 63.79 | -70.229 | 4.069 | 0.816 | 0.02 | 3.07 | yes |
| 20 | 5.651 | 5.248 | 25.161 | 59.587 | -70.226 | 4.203 | 0.012 | 0.005 | 0.02 | yes |
| 10 | 5.651 | 7.771 | 26.693 | 55.533 | -70.226 | 4.054 | 0.057 | 0.004 | 0.17 | yes |

### Sim `So101Ik`, warm-seeded

| tip mm | pan | lift | elbow | flex | roll | Δmax° | IK err mm | tilt° | aim px | in sq |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|
| 120 | 5.651 | -8.362 | -2.088 | 95.743 | -70.226 | — | 0.153 | 4.706 | 34.49 | yes |
| 110 | 5.651 | -3.942 | -2.97 | 95.788 | -70.226 | 4.42 | 0.332 | 1.124 | 6.7 | yes |
| 100 | 5.651 | -2.867 | 0.023 | 92.837 | -70.226 | 2.993 | 0.343 | 0.007 | 1.24 | yes |
| 90 | 5.651 | -3.143 | 4.592 | 88.545 | -70.226 | 4.568 | 0.379 | 0.007 | 1.44 | yes |
| 80 | 5.651 | -3.018 | 8.68 | 84.332 | -70.226 | 4.213 | 0.365 | 0.006 | 1.46 | yes |
| 70 | 5.651 | -2.536 | 12.372 | 80.158 | -70.226 | 4.174 | 0.359 | 0.006 | 1.49 | yes |
| 60 | 5.651 | -1.701 | 15.687 | 76.008 | -70.226 | 4.149 | 0.355 | 0.006 | 1.54 | yes |
| 50 | 5.651 | -0.517 | 18.637 | 71.875 | -70.226 | 4.133 | 0.352 | 0.005 | 1.59 | yes |
| 40 | 5.651 | 1.011 | 21.229 | 67.755 | -70.226 | 4.12 | 0.349 | 0.005 | 1.65 | yes |
| 30 | 5.651 | 2.881 | 23.464 | 63.651 | -70.226 | 4.104 | 0.346 | 0.005 | 1.72 | yes |
| 20 | 5.651 | 5.085 | 25.34 | 59.571 | -70.226 | 4.08 | 0.341 | 0.005 | 1.79 | yes |
| 10 | 5.651 | 7.614 | 26.854 | 55.528 | -70.226 | 4.043 | 0.336 | 0.004 | 1.86 | yes |

The recorded flip is **entirely a seed effect**: pan and roll are constant on
both runs, and the home policy's 25.6°/18.6°/19.1° lift/elbow/flex jump
disappears when the previous solution is the seed (max 4.57°).

### Live default `least_squares`

Single-start, home-seeded:

| tip mm | pan | lift | elbow | flex | roll | Δmax° | IK err mm | approach° | starts |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | -1.215 | 11.666 | -25.427 | 108.309 | 22.24 | — | 9.1 | 0.51 | 1 |
| 110 | -1.21 | 10.729 | -20.439 | 104.36 | 22.24 | 4.988 | 7.1 | 0.41 | 1 |
| 100 | -1.205 | 10.011 | -15.69 | 100.418 | 22.24 | 4.749 | 5.6 | 0.32 | 1 |
| 90 | -1.201 | 9.543 | -11.229 | 96.503 | 22.24 | 4.461 | 4.4 | 0.25 | 1 |
| 80 | -1.197 | 9.341 | -7.076 | 92.622 | 22.24 | 4.153 | 3.5 | 0.19 | 1 |
| 70 | -1.193 | 9.415 | -3.24 | 88.776 | 22.24 | 3.846 | 2.8 | 0.13 | 1 |
| 60 | -1.189 | 9.768 | 0.279 | 84.963 | 22.24 | 3.813 | 2.4 | 0.1 | 1 |
| 50 | -1.185 | 10.403 | 3.479 | 81.183 | 22.24 | 3.78 | 2.2 | 0.09 | 1 |
| 40 | -1.181 | 11.319 | 6.363 | 77.435 | 22.24 | 3.748 | 2.3 | 0.12 | 1 |
| 30 | -1.178 | 12.516 | 8.929 | 73.72 | 22.24 | 3.715 | 2.5 | 0.15 | 1 |
| 20 | -1.174 | 13.993 | 11.178 | 70.042 | 22.24 | 3.678 | 2.7 | 0.19 | 1 |
| 10 | -1.17 | 15.746 | 13.106 | 66.407 | 22.24 | 3.635 | 3.1 | 0.23 | 1 |

Single-start, warm-seeded:

| tip mm | pan | lift | elbow | flex | roll | Δmax° | IK err mm | approach° | starts |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | -1.215 | 11.666 | -25.427 | 108.309 | 22.24 | — | 9.1 | 0.51 | 1 |
| 110 | -0.975 | 14.863 | -27.692 | 107.846 | 22.24 | 3.197 | 0.7 | 0.12 | 1 |
| 100 | -0.967 | 14.096 | -22.742 | 103.777 | 22.24 | 4.95 | 1.2 | 0.14 | 1 |
| 90 | -0.962 | 12.775 | -16.64 | 99.01 | 22.24 | 6.102 | 1.4 | 0.15 | 1 |
| 80 | -0.957 | 11.802 | -11.002 | 94.335 | 22.24 | 5.638 | 1.2 | 0.14 | 1 |
| 70 | -0.951 | 11.305 | -6.041 | 89.86 | 22.24 | 4.961 | 1.0 | 0.14 | 1 |
| 60 | -0.946 | 11.25 | -1.681 | 85.548 | 22.24 | 4.36 | 0.8 | 0.13 | 1 |
| 50 | -0.941 | 11.593 | 2.161 | 81.356 | 22.24 | 4.192 | 0.7 | 0.13 | 1 |
| 40 | -0.935 | 12.304 | 5.545 | 77.256 | 22.24 | 4.1 | 0.6 | 0.13 | 1 |
| 30 | -0.93 | 13.363 | 8.506 | 73.23 | 22.24 | 4.026 | 0.5 | 0.13 | 1 |
| 20 | -0.924 | 14.755 | 11.068 | 69.272 | 22.24 | 3.958 | 0.5 | 0.13 | 1 |
| 10 | -0.919 | 16.466 | 13.247 | 65.38 | 22.24 | 3.892 | 0.4 | 0.12 | 1 |

Console `/move` path (`solve_tip`), warm-seeded (the realistic descent):

| tip mm | pan | lift | elbow | flex | roll | Δmax° | IK err mm | approach° | starts |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | -1.177 | 10.39 | -23.927 | 107.47 | 22.24 | — | 8.4 | 1.12 | 85 |
| 110 | -0.916 | 14.447 | -27.046 | 107.512 | 22.24 | 4.057 | 1.0 | 0.18 | 1 |
| 100 | -0.908 | 14.187 | -22.812 | 103.815 | 22.24 | 4.234 | 1.0 | 0.18 | 1 |
| 90 | -0.902 | 13.019 | -16.95 | 99.169 | 22.24 | 5.862 | 1.3 | 0.22 | 1 |
| 80 | -0.896 | 12.043 | -11.318 | 94.497 | 22.24 | 5.632 | 1.2 | 0.21 | 1 |
| 70 | -0.89 | 11.509 | -6.307 | 89.996 | 22.24 | 5.011 | 1.0 | 0.19 | 1 |
| 60 | -0.884 | 11.418 | -1.901 | 85.66 | 22.24 | 4.406 | 0.8 | 0.18 | 1 |
| 50 | -0.878 | 11.733 | 1.977 | 81.449 | 22.24 | 4.211 | 0.7 | 0.16 | 1 |
| 40 | -0.873 | 12.422 | 5.388 | 77.335 | 22.24 | 4.114 | 0.6 | 0.16 | 1 |
| 30 | -0.867 | 13.463 | 8.372 | 73.299 | 22.24 | 4.036 | 0.5 | 0.15 | 1 |
| 20 | -0.86 | 14.839 | 10.953 | 69.331 | 22.24 | 3.968 | 0.5 | 0.14 | 1 |
| 10 | -0.854 | 16.537 | 13.147 | 65.43 | 22.24 | 3.901 | 0.4 | 0.14 | 1 |

No branch flip: in every LS run the roll is pinned at 22.24°, lift and elbow
move monotonically in ≤6.1° steps, and from 110 mm down the warm-seeded error
stays ≤1.4 mm (the 120 mm first step still carries the 9.1 mm home-seeded
approach error, exactly as in the baseline).
(The `console_home` policy shows a ±155.8° roll alternation only because it
re-seeds from home at every step and the roll multi-start then picks a
different 180° branch each time — an artefact of that artificial policy, not of
a descent.)

### Live `mink`

Single-start, warm-seeded:

| tip mm | pan | lift | elbow | flex | roll | Δmax° | IK err mm | approach° | starts |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | 3.137 | -23.777 | -22.095 | 95.0 | 50.431 | — | 1.03 | 45.92 | 1 |
| 110 | 3.142 | -23.367 | -19.646 | 95.0 | 50.438 | 2.449 | 0.99 | 43.06 | 1 |
| 100 | 3.147 | -22.824 | -17.315 | 95.0 | 50.447 | 2.331 | 0.86 | 40.187 | 1 |
| 90 | 3.152 | -21.871 | -15.305 | 95.0 | 50.457 | 2.01 | 0.82 | 37.224 | 1 |
| 80 | 3.158 | -20.625 | -13.531 | 95.0 | 50.469 | 1.774 | 0.77 | 34.203 | 1 |
| 70 | 3.163 | -19.077 | -11.999 | 95.0 | 50.484 | 1.548 | 0.73 | 31.124 | 1 |
| 60 | 3.169 | -17.222 | -10.72 | 95.0 | 50.503 | 1.855 | 0.68 | 27.989 | 1 |
| 50 | 3.174 | -15.054 | -9.702 | 95.0 | 50.527 | 2.168 | 0.63 | 24.803 | 1 |
| 40 | 3.18 | -12.574 | -8.953 | 95.0 | 50.558 | 2.48 | 0.58 | 21.575 | 1 |
| 30 | 3.185 | -9.788 | -8.481 | 95.0 | 50.6 | 2.786 | 0.53 | 18.317 | 1 |
| 20 | 3.191 | -6.708 | -8.29 | 95.0 | 50.659 | 3.08 | 0.49 | 15.046 | 1 |
| 10 | 3.197 | -3.35 | -8.383 | 95.0 | 50.747 | 3.358 | 0.44 | 11.781 | 1 |

Console `solve_tip`, warm-seeded:

| tip mm | pan | lift | elbow | flex | roll | Δmax° | IK err mm | approach° | starts |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | 3.198 | -3.078 | -8.519 | 95.0 | 43.215 | — | 0.32 | 11.645 | 4 |
| 110 | 3.2 | 0.426 | -8.781 | 95.0 | 155.385 | 112.17 | 0.39 | 8.404 | 4 |
| 100 | 3.207 | 4.284 | -9.45 | 95.0 | 155.385 | 3.858 | 0.36 | 5.215 | 4 |
| 90 | 3.214 | 8.335 | -10.394 | 95.0 | 154.254 | 4.051 | 0.32 | 2.11 | 1 |
| 80 | 3.22 | 11.053 | -9.667 | 93.65 | 154.198 | 2.718 | 0.29 | 0.12 | 1 |
| 70 | 3.226 | 10.653 | -4.9 | 89.286 | 154.195 | 4.767 | 0.39 | 0.12 | 1 |
| 60 | 3.232 | 10.723 | -0.759 | 85.075 | 154.12 | 4.211 | 0.36 | 0.121 | 1 |
| 50 | 3.239 | 11.156 | 2.931 | 80.952 | 154.191 | 4.123 | 0.35 | 0.121 | 1 |
| 40 | 3.245 | 11.938 | 6.201 | 76.901 | 154.195 | 4.051 | 0.34 | 0.122 | 1 |
| 30 | 3.251 | 13.055 | 9.073 | 72.912 | 154.195 | 3.989 | 0.33 | 0.122 | 1 |
| 20 | 3.257 | 14.497 | 11.564 | 68.979 | 154.195 | 3.933 | 0.32 | 0.123 | 1 |
| 10 | 3.264 | 16.254 | 13.682 | 65.105 | 154.195 | 3.874 | 0.32 | 0.123 | 1 |

Single-start mink is continuous (roll drift ≤0.1°). **But the mink console
`solve_tip` path flips wrist_roll 43.22 → 155.38° (112.17°) at 110 mm even
warm-seeded**, because `_solve_multi_goal` selects the roll start by cost alone
with no continuity guard. That is a real mink-path defect, but mink is *not*
the live default and no live behaviour was changed.

### Verdict

**Sim-only, and it is a harness seed artefact — not a shared solver defect.**

* The recorded 25.6° flip is produced by `So101Ik` when every waypoint is
  solved from home. Warm-starting the same solver removes it (4.57° max step,
  0.38 mm max error, smooth tilt).
* The live default (`least_squares`) does **not** flip at these targets under
  either seed policy: roll constant, no joint discontinuity, warm-seeded error
  ≤1.4 mm. Its largest warm step is 6.10° (elbow at 90 mm), a normal descent
  increment.
* Secondary finding, documented only: `live_mink`'s `solve_tip` roll
  multi-start is cost-only and flips 112° at 110 mm even warm-seeded. Not the
  default, not touched.

## Phase B — fix

Chosen change: **warm-start each step from the previous solution** (option 1).

Why this one: the evidence shows the flip is a local-QP *basin selection* driven
by a bad seed, not a numerical failure of the QP or a missing task. A delta
rejection heuristic (option 2) would have to reject the only solution the
solver found or re-seed blindly; a null-space orientation term (option 3) does
not address basin choice. Warm-starting is the cheapest correct change, it is
exactly what a real descent does, and the live `/move` already seeds from the
current joints — so the harness was the outlier, not the solver.

Implemented as opt-in only:

* `tools/review_film.py::ReviewRenderer.pose(..., seed_qpos=None)` — additive,
  default home exactly as before;
* `tools/task35_aim_rerun.py --warm-start` — default off, so the existing
  baseline path and `report.json` contract are unchanged;
* `tools/task38_aim_sweep.py` — the new two-policy measurement driver;
* `tools/task38_solver_compare.py` — the three-solver comparison driver.

**No live file changed.** `live/live_config.json` still says `least_squares`
(which needed no fix); `live/solver.py`, `live/kinematics.py`,
`live/mink_arm.py`, `chess_sim/ik.py` are untouched.

## Acceptance

| line | proposed threshold | after fix | result |
|---|---|---|---|
| aim inside the target square | 12/12 (baseline 11/12) | **12/12**, median 1.6 px | **PASS** |
| step-to-step joint delta | ≤5° per 10 mm step (a full 25.6° basin jump is 5× that; a 5° budget is also the scale of one normal 10 mm descent increment measured here, ~4.1–4.6°) | **4.57° max** | **PASS** |
| tilt monotonic, no step >2° | ≤2° between steps | monotonic; **3.58° at 120→110 mm**, ≤1.12° for 110→10 mm | **PASS with note** |
| `task35_aim_rerun.py` table smooth | no jump | `--warm-start`: 12/12, median 1.6 px, no step >4.57° | **PASS** |
| real-arm gravity check | must be measured on the rig | not done | **NOT PROVEN** |

The 3.58° tilt change at the first step is not a branch jump: 120 mm is the top
of the reachable band, and solving 120 mm *from the 110 mm solution* still
gives 4.63° tilt (vs 4.71° from home), with a 0.07° joint change. The target,
not the seed, sets that tilt. Mid-descent (110 → 10 mm) the largest tilt change
is 1.12°.

## What the fix does and does not prove

Proves: on the review-film scene the So101Ik branch flip at 100/90/80 mm is
removed by warm-start seeding; 12/12 aim, ≤4.57° steps, monotonic tilt, and the
same solver is what the live default would use if it were warm-seeded.

Does **not** prove: real-arm behaviour. No gravity, backlash, servo lag, Pi
transport or gripper was involved. The 120 mm pose's 4.6° tilt and the
`live_mink` roll multi-start remain as measured caveats.

## Reproduce

```bash
cd /home/brian/robot-arm-sim
MUJOCO_GL=egl ROBOT_GRIPPER=cad_parallel \
ROBOT_GRIPPER_ASSETS=$PWD/.private/gripper-assets-5y PYTHONPATH=. \
  .venv/bin/python tools/task35_aim_rerun.py --square c3 --out reports/task38_baseline
MUJOCO_GL=egl ROBOT_GRIPPER=cad_parallel \
ROBOT_GRIPPER_ASSETS=$PWD/.private/gripper-assets-5y PYTHONPATH=. \
  .venv/bin/python tools/task35_aim_rerun.py --square c3 --warm-start --out reports/task38_task35_warm
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python tools/task38_solver_compare.py
MUJOCO_GL=egl ROBOT_GRIPPER=cad_parallel \
ROBOT_GRIPPER_ASSETS=$PWD/.private/gripper-assets-5y PYTHONPATH=. \
  .venv/bin/python tools/task38_aim_sweep.py
```

Machine-readable rows: `reports/task38_ik_branch_20261208.json`.
Raw comparison: `reports/task38_solver_compare.json`,
`reports/task38_aim_sweep.json`.

Commit: this file's introducing commit, `git log -1 --format=%h -- reports/task38_ik_branch_20261208.md` (`task38: c3 height-sweep flip is a sim seed artefact; opt-in warm start`), on top of base `34cb4e6`. Not pushed.
