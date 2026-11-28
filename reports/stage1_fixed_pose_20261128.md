# Stage 1 — fixed-approach-pose square-centre homing (2026-11-28)

Status: **physical qualification complete, gate NOT met overall (3/5 targets)**.
The accepted target is the nominal square centre in board mm (no piece
required, no piece detection). Homing runs from the stored home pose, with the
camera-to-jaw offset measured once at that pose. No gripper actuation, no
containers, no calibration/rig edits, no push, no stages 2–3.

## 1. Environment

- Power: `BC250 Running` ON, `BC250 Power` ON. OS via the `cachyos` SSH alias:
  `cachyos-x8664`, `PRETTY_NAME="CachyOS"`, kernel `7.3.4-1.2-bc250-test`.
  Already in CachyOS; no boot wrapper needed.
- `git pull --ff-only`: `Already up to date.` Head `0be9d2d` ("home: accept
  50mm lateral offset per Brian decision (2026-11-28)") as the brief requires
  (local label `63ecdd2` is the same commit). No tracked tree changes at start;
  untracked scratch preserved.
- Pi bridge `http://192.168.1.167:8100/state`: `mode REMOTE`, `armed true`,
  `fault null`, `estop false`, gripper 50.29 throughout. `tools/rig_state.py
  verify`: all four canonical files `ok`, "MATCHES the manifest".
- Laser left at its off default; `chess_sim.fiducials.detect_markers` suppresses
  laser by default and applies one-per-id. Mat tags (id 1) were filtered to the
  printed-face id range 5–36 in `stage1_homing_irl.FaceBoard`, which keeps the
  same PnP math and prevents `Board.solve()` raising on a non-face marker.
- Runner env on every run: `ROBOT_GRIPPER=cad_parallel`,
  `ROBOT_GRIPPER_ASSETS=.private/gripper-assets-5y`, `ROBOT_PIECE_SET=printed`,
  `ROBOT_PIECE_ASSETS=.private/piece-assets-v9-brian-parallel-knight`,
  `PYTHONPATH=.`; launcher `~/.local/bin/robot-arm-sim python|test`.

## 2. Approach pose

The **stored home pose** is the fixed approach pose — repeatable, inside the
50 mm gate, and the only pose known to see the board. Exact measured bridge
joints at run time (deg): pan −12.4, lift −12.79, elbow 5.93, flex 97.98,
roll 0.09, gripper 50.29 (stored `recovery_joints` −12.37/−13.02/4.80/98.34/
0.00/43.88, gripper held at measured value by `/recover`).
- `home_arm.py --check` printed `tip (17.7, −23.2, 120.3) mm | 29.2 mm from
  centre`, inside the 50 mm gate.
- Marker ids visible at home: `[18, 22, 23, 26]` (4 ids, 16 corners) on every
  calibration frame; rms 3.25–4.75 px (all < 6 px).
- Repeatability: 12/12 calibration frames passed the gate; camera board gaze
  std ~0.03 mm; offset std `(0.04, 0.034) mm`, range `(0.13, 0.11) mm`.
- Roll branch +0.09° held on every one of 27 executed move legs; zero branch
  changes.
- Justified roll alternative: the brief's roll ≈ −16.4° is where the
  display-only tip pixel `(320,152)` was annotated; the stored tip pixel is
  actually `(320,250)` at roll 67.6°. At the fixed home pose homing uses board
  mm from PnP only, so no pose-specific image pixel is reused.

## 3. Offset measurement

Method (`reports/stage1_homing_irl_20261128.json`, field `offset`): with the
arm at the fixed home pose and laser off, take gate-passing PnP frames; for each,
`offset = FK jaw-tip board xy − board.unproject((320,240), z=0)` where the
unprojection uses that frame's PnP solution. This is the rendered-frame PnP
gaze, not a hand-written projection. The representative value is the **median**
across frames, with std/range reported (per the corrected brief).

- Frames: 12/12 passed the 6 px RMS / ≥2 ids gate (ids `[18,22,23,26]`).
- **Median offset = (41.575, −48.640) mm**, std `(0.040, 0.034) mm`, range
  `(0.13, 0.11) mm`. Jaw tip is ~41.6 mm +x and ~48.6 mm −y from the camera
  gaze on the board plane — the parallax the fixed pose absorbs.
- Per-frame offsets in x: 41.54–41.64 mm; in y: −48.58 to −48.69 mm.
- Earlier read-only scans at the same pose gave medians `[41.72, −49.11]`
  (19/40 gate-passing) and `[41.66, −49.10]` (14/14); the run-to-run spread is
  ~0.5–1.5 mm, larger than the within-run spread. The run's own median was used.

## 4. Converge primitive (declared before evaluation)

`tools/stage1_converge.py` + `tests/test_stage1_converge.py` (pure, no arm
motion) and the physical driver `tools/stage1_homing_irl.py`.
- Gate: **final |tip − square centre| ≤ 3.0 mm**, declared before runs.
- Iteration cap: 6; gain 1.0 for the reported run (0.7 also tested); max step
  25 mm; stop rules: converged / cap / lost detection / z-drift > 15 mm;
  deadband ≤ 4 mm → one 6 mm overshoot then return; overshoot excluded from
  stall detection.
- Per leg: print body → dry-run → local `_path_clearance` (2° samples, keep-in
  box) → branch-delta check (≤5°) → execute → verify roll/fault/tip. Home
  before every target; leave homed at end. Gripper never commanded; `/recover`
  provably holds `start[5]` and bridge gripper stayed 50.29.
- Motion primitive: `/move rel` with `dx_mm,dy_mm` in board axes and `dz_mm=0`
  (branch-safe). Body-frame delta = bounded residual of the PnP gaze toward
  `(square centre − offset)`; re-detect each iteration.
- New regression test: `~/.local/bin/robot-arm-sim test
  tests/test_stage1_converge.py --tb=short` → `7 passed in 0.02s`.
- Full suite: `~/.local/bin/robot-arm-sim test --junitxml=/tmp/stage1_full.xml`
  → `2 failed, 290 passed, 22 skipped in 166.68s (0:02:46)`; junit `tests=314
  failures=2 skipped=22 errors=0`. Baseline at `0be9d2d` was 302/278/22/2; +12
  = 7 new tests + 5 previously deselected. Failures are exactly the two known
  pre-existing ones (`test_dual::test_legacy_fixture_both_arms_physically_lift_and_place`,
  `test_wrist_scan_runner::test_runner_registers_and_labels_a_sim_board`); no
  new failure and none silenced.

## 5. Physical qualification (final run, gain 1.0, z-drift stop 15 mm)

Receipt: `reports/stage1_homing_irl_20261128.json`; full printout:
`reports/stage1_homing_irl_20261128.log`. Errors are true FK jaw-tip distance
to the nominal square centre (board mm). `err_pnp` is the gaze residual.

| square | target mm | before mm | after mm | iterations | status | pass (≤3 mm) | 409s | branch changes |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| e5 | (14, 14) | 38.28 | **2.62** | 2 | converged | YES | 0 | 0 |
| d5 | (−14, 14) | 49.27 | **2.75** | 2 | converged | YES | 0 | 0 |
| f5 | (42, 14) | 44.99 | **25.04** | 3 | z_drift | NO | 0 | 0 |
| e4 | (14, −14) | 10.92 | **1.43** | 1 | converged | YES | 0 | 0 |
| e6 | (14, 42) | 65.39 | **5.19** | 3 | z_drift | NO | 0 | 0 |

Per-iteration detail (FK / PnP mm, ids, rms px, tip z mm):

- **e5**: it0 38.28/38.23, ids 4, rms 3.51, z 121.6; it1 13.72/12.96, ids 4,
  rms 2.80, z 115.8; it2 2.62/1.64, ids 4, rms 2.90, z 111.3. Passed.
- **d5**: it0 49.27/49.11, ids 4, rms 3.83, z 121.2; it1 24.32/21.84, ids 3,
  rms 2.54, z 116.5; it2 2.75/5.06, ids 2, rms 2.30, z 112.6. Passed.
- **f5**: it0 44.99/44.62, ids 4, rms 3.91, z 121.2; it1 19.89/23.00, ids 3,
  rms 2.79, z 115.9; it2 3.71/22.85, ids 5, rms 2.16, z 111.6; it3
  25.04/12.06, ids 3, rms 2.61, z 106.2 — stop on z drift after an overshoot
  pushed the jaw past the target and off-height. Failed.
- **e4**: it0 10.92/10.66, ids 5, rms 4.07, z 121.2; it1 1.43/3.12, ids 5,
  rms 3.25, z 116.7. Passed.
- **e6**: it0 65.39/44.87, ids 2, rms 2.54, z 120.8; it1 40.74/39.45, ids 5,
  rms 3.33, z 114.7; it2 18.32/18.61, ids 5, rms 3.83, z 107.9; it3
  5.19/6.22, ids 4, rms 2.81, z 100.1 — stop on z drift at 5.19 mm, just
  outside the gate. Failed.

Distribution of final errors: 2.62, 2.75, 25.04, 1.43, 5.19 mm; median
2.75 mm, mean 7.41 mm. Before errors: 38.28, 49.27, 44.99, 10.92, 65.39 mm.
Total executed move legs including approaches/homes: 27; zero HTTP 409s on
executed legs, zero branch changes, zero faults. Gripper 50.29 before and
after; arm homed at end (`/recover` ok, 2 legs).

Root cause of the two failures: every `rel` leg with `dz=0` still drops the jaw
tip ~4–5 mm (settle/sag). After 2–3 legs the tip leaves the height at which the
offset was calibrated, so the fixed-pose offset stops being valid. f5 also
showed a PnP/FK disagreement at the last step (gaze said near target, FK did
not) with only 2–3 markers near the board edge. The 3.0 mm gate was **not**
tuned.

Other configurations honestly tried and preserved:
- `reports/stage1_homing_irl_run1_20261128.json` (gain 0.7, drift stop 15 mm):
  before [37.90, 49.46, 44.83, 10.83, 64.91] → after [4.54, 11.04, 2.73,
  1.00, 6.80] mm, iterations [5,5,2,3,3], 2/5 pass, 0 409 / 0 branch changes.
- `reports/stage1_homing_irl_abort2_20261128.json`: absolute `xyz` targets to
  hold z produced a pre-move branch flip (+0.09 → −87.98°) on leg 2 — refused
  before any motion, arm re-homed. Large `rel dz` produced a 409 dry-run
  refusal ("off by 7.9 mm") — also no motion. Both are recorded, not hidden.

## 6. Files / commit

Added (untracked): `tools/stage1_{converge,homing_irl,offset_scan,pose_seek,
pose_compare,probe_piece,detect_scan,rawface_check,bridge_check}.py`,
`tests/test_stage1_converge.py`, `reports/stage1_{fixed_pose,homing_irl_20261128,
homing_irl_20261128.log,offset_scan_20261128,pose_seek,pose_compare,preflight_p1,
detect_scan_frame.jpg,homing_dryrun,homing_irl_run1_20261128,homing_irl_abort2_20261128}`.
A stray untracked `tools/test_stage1_converge.py` exists on the remote from an
earlier broad `scp`; it is not part of the intended change set.

`git diff --check` clean on the BC-250. Committed locally on the BC-250 (no
push): the tooling, regression test and receipt are verified — the regression
passes, the full suite's two failures are unchanged, and the physical run
executed all legs with the safety gates holding. The 3/5 gate result is an
honest measured finding, not a verification failure; the commit message says
so explicitly. The stray `tools/test_stage1_converge.py` and the regenerated
`reports/p1_*.png` were not staged. Receipt path:
`reports/stage1_fixed_pose_20261128.md`.

## 7. What remains / disagreements

- Stage 1 exit criterion (measured convergence at the fixed pose, not a lucky
  grab) is **not met**: 3/5 targets passed. The failures are diagnosed (z sag
  invalidates the fixed-pose offset) and reproducible. No gate was weakened.
- Fix candidates, not applied: re-calibrate the offset as a function of tip z,
  or restore z each leg via a branch-safe joint-space move (not attempted —
  an absolute `xyz` solve flipped roll and a large `rel dz` hit 409), or drive
  from a lower fixed standoff where fewer legs are needed. These need an owner
  decision; no new stack was invented.
- I used the stored home pose rather than a distinct −16.4° approach pose;
  justified by the pose-specific tip pixel and the fixed-pose board-mm method.
- `tools/stage1_homing_irl.py` filters non-face marker ids (5–36) to stop
  `Board.solve()` crashing on a mat tag; PnP math is unchanged.


## 8. Option 1 follow-up — height-dependent O(z) (2026-11-28, Brian's call)

Brian chose option 1. Implemented `tools/stage1_offset_model.py` (pure,
deterministic piecewise-linear O(z), clamped outside the measured corridor) + 6
regression tests, all passing on the BC-250 (`test
tests/test_stage1_offset_model.py --tb=short` → `6 passed in 0.02s`).
Measured O at five heights with `tools/stage1_measure_offset_by_z.py` (home
first, small branch-safe `rel dz` legs, every leg printed/dry-run/clearance-
checked, gate-passing frames only, homed at end; receipt
`reports/stage1_offset_by_z_20261128.json`):

| tip z mm | O_x mm | O_y mm | RMS median px | min ids | frames |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 116.3 | 41.47 | −50.43 | 4.50 | 5 | 8/8 |
| 112.3 | 41.44 | −50.97 | 3.40 | 2 | 8/8 |
| 107.0 | 40.72 | −50.81 | 4.47 | 4 | 6/8 |
| 102.3 | 40.89 | −49.73 | 2.95 | 4 | 8/8 |
| 97.4  | 40.24 | −48.94 | 2.67 | 2 | 8/8 |

The measured height dependence is small (O_x −1.23 mm, O_y +1.49 mm over a
19 mm drop) — much smaller than the +4..+8 mm spikes in the earlier
reconstruction, which were detection noise, not a height law.

Three physical configurations, same five square targets, same pre-declared
3.0 mm gate, zero 409s and zero branch changes in every run:

| configuration | after errors mm (e5,d5,f5,e4,e6) | pass |
| --- | --- | ---: |
| constant O, gain 1.0, drift stop 15 mm (`stage1_homing_irl_20261128.json`) | 2.62, 2.75, 25.04, 1.43, 5.19 | 3/5 |
| constant O, gain 1.0, drift stop 15 mm confirmation (`stage1_homing_irl_confirm_20261128.json`, O median [41.915,−49.15]) | 2.53, 2.69, 14.06, 2.38, 5.11 | 3/5 |
| O(z) model, gain 1.0, overshoot on, drift stop 25 (`stage1_homing_irl_oz_20261128.json`) | 4.46, 2.96, 12.38, 2.33, 16.05 | 2/5 |
| O(z) model, gain 0.8, overshoot off, drift stop 25 (`stage1_homing_irl_oz2_20261128.json`) | 5.18, 24.90, 1.39, 1.94, 7.67 | 2/5 |

Conclusion: **option 1 did not improve the gate result.** The dominant residual
is not offset height dependence (measured ~1 mm) but per-leg IK/settle noise
(up to ~8 mm on large `rel` legs) and PnP/FK disagreement at edge squares
(f5: PnP said 2.03 mm while true FK error was 12.09 mm). The overshoot rule
also pushed e5 from 3.49 to 10.97 mm when PnP under-reported error, so an
overshoot-off variant was tried. No gate was weakened and no result was tuned
after seeing a pass. Best reproducible result remains 3/5 with the constant
offset. Arm homed and gripper 50.29 at the end of every run.
