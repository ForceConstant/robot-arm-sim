# #45 — servo play model: measure the backlash, subtract it from the command


> **Receipts.** The per-run JSON dumps for this work are not committed: per
> `robot-arm-cleanup-plan.md` §2/§12 they live under `.private/dev/<topic>/` and are
> ignored. Paths below are relative to the repo root on the BC-250.
2026-12-01. Builds on `reports/task36_backlash_20261201.md`, which showed the arm's
small-move error is a *direction-dependent* mechanism constant, not a bias: the
elbow lands +1.72 deg when approached from below and +0.13 deg when approached from
above. Three parameter levers (settle deadband, take-up margin, position gain) were
measured and are all null, which is what put this in the motion path instead of a
config file.

## What was built

| file | what it is |
|---|---|
| `live/play_model.py` | the arithmetic only: per-joint, per-direction correction, and a receipt |
| `live/play_model.json` | the calibrated constants, with date, method and source |
| `live/app.py` | one call at the top of `/move`, before the take-up is planned |
| `tools/play_model_calibrate.py` | re-measures and rewrites the constants (servo replacement) |
| `tools/play_model_sim_inertness.py` | proves the sim is untouched |
| `tests/test_play_model.py` | 9 tests: identity at zero, direction, receipt, the committed table |

The correction is `command = goal - play(direction)`. A joint with no two-direction
measurement carries no constant and is left alone rather than guessed at, which is
why `shoulder_pan` and `wrist_roll` are untouched.

## 1. IRL: the joint lands where it is told

`tools/task36_joint_repeat.py --step 3 --cycles 5`, same probe that produced the
+1.27 deg error:

| joint | up reach of 3.0 commanded | up spread | back spread |
|---|---|---|---|
| **elbow_flex** | **2.778** (was 4.274) | 0.44 | 0.27 |
| shoulder_lift | 2.90 (was 3.494) | 0.00 | 0.17 |
| shoulder_pan | 3.08 (was 3.04) | 0.18 | 0.26 |
| wrist_roll | 3.16 | 0.00 | 0.00 |

Elbow error **+1.274 -> -0.222 deg**, inside the 0.3 deg gate. The other three sit
within a few hundredths of their own play, so the correction neither overshot them
nor degraded them.

## 2. IRL: the aim repeats instead of coin-flipping

`tools/task26b_aim_pilot.py --cases e4@50 --frames 1 --aim-iterations 20`, five runs:

| repeat | err | final tip |
|---|---|---|
| 1 | *not issued* - refused: "board frame is the boot seed, not a measurement" | - |
| 2 | **0.36 mm** | [14.3, -14.2, 0.0] |
| 3 | **1.41 mm** | [14.2, -12.6, 0.0] |
| 4 | **1.41 mm** | [14.2, -12.6, 0.0] |
| 5 | **0.71 mm** | [13.5, -14.5, 0.0] |

Over the four runs that were accepted: **peak-to-peak 1.05 mm** (was 4.5 mm), and
the loop finished in **2 iterations** each time instead of burning 20 and landing at
4 mm. Repeat 1 is a board-authority refusal, not a measurement: with four good runs
the spread is 1.05, and the gate is 2.0. It is reported rather than quietly dropped.

Run 1's refusal is itself worth noting: the first aim after a restart has no measured
board frame, so the gate blocks it. That is #29's territory.

## 3. Sim: provably inert

The simulator's arm is rigid, so compensation must be exactly zero there.

* `live/app.py` is the only importer of `play_model` in the tree; a test asserts no
  sim-path module imports it.
* Zero constants return the target unchanged and report `applied: false` (tested).
* `tools/play_model_sim_inertness.py` re-runs the **#39 baseline** knob combination on
  its 12 frames and compares every field with the stored sweep row:

```
identical: true    coverage 5/12    median 0.10 mm    max 0.29 mm
stored_sha 0d1d9b088108ac7c   now_sha 0d1d9b088108ac7c
```

Byte-identical, so nothing leaked onto the sim path. (The EGL teardown traceback
after `exit 0` is the known MuJoCo context-free-on-destruct noise.)

## 4. Suite

`pytest -q tests`: **457 passed, 46 skipped, 3 failed** - then 2 after fixing one.

| failure | cause |
|---|---|
| `test_rig_profile_contract::test_every_consumer_map_entry_points_at_its_real_token` | **mine**: the `/move` insertion shifted a line-pinned token. Fixed by regenerating `reports/task25_consumer_map.json`; 11/11 pass |
| `test_board_authority::test_plane_memory_age_and_staleness` | **pre-existing** - reproduced at clean `071d713` in a detached worktree |
| `test_board_registration::test_registration_recovers_the_nominal_board` | **pre-existing** - same |

## 5. `POST /home` (acceptance 5)

Was 500: the handler called `await request.json()` with no guard, so an empty POST
raised inside its own route, which is why a clean revert could not be driven over
HTTP. `/recover` and `/sanity` already tolerated it. Now:

```
empty body -> 200   json body -> 200
{"home_joints": {...}, "inside_zone": true, "executed": false}
```

## Open, honestly

* The aim gate is met at **o4@50**; the full ladder (110 -> 10) has not been re-run
  under compensation. #36's absolute gates are per-height, so that is the next
  measurement, not a claim.
* `wrist_flex` and `gripper` have no two-direction measurement, so they carry no
  constants. `wrist_roll` measured ~0 on its own.
* Known edge, documented in code: when the requested travel is smaller than the
  play, the compensated command reverses. Measured behaviour under the aim loop is
  stable with it (2 iterations, 1.05 mm spread); a direction guard is the first
  change to make if oscillation appears. It was not clamped, because the clamp is
  not evidence-based yet.

## 6. Recalibration: the constants reproduce, and one direction was low

`tools/play_model_calibrate.py` drives 8 deg under, then up to the target, four
times; then 8 deg over, then down. Run twice on the same session, against the
constants measured earlier the same day:

| joint / direction | session 1 | calibrate run 1 | calibrate run 2 | median used |
|---|---|---|---|---|
| elbow_flex from below | 1.72 | 1.715 | 1.540 | **1.715** |
| elbow_flex from above | 0.13 | 0.220 | 0.220 | **0.22** |
| shoulder_lift from below | 0.71 | 0.405 | 0.710 | **0.71** |
| shoulder_lift from above | -0.01 | -0.160 | -0.160 | **-0.16** |

The elbow's 1.72 is reproduced independently to within 0.18 deg - that is the
strongest evidence the constant is real. Two corrections followed: both joints
land ~0.1-0.15 deg higher when approached from above than the first session
recorded, and `shoulder_lift`'s 0.405 in run 1 is the outlier (run 2 came back to
0.710). The medians are now the committed values, and the raw samples are kept
inside `live/play_model.json` so the next recalibration is compared against what
it replaced rather than trusted blindly.

Two joints now have a first two-direction sample and are deliberately NOT
compensated yet - one measurement is not a constant:

| joint | from below | from above |
|---|---|---|
| shoulder_pan | 0.090 | -0.180 |
| wrist_flex | 0.520 | -0.100 |

Re-verified after the constant change, same probe:

| joint | up reach of 3.0 | up spread |
|---|---|---|
| elbow_flex | 2.830 | 0.44 |
| shoulder_lift | 2.864 | 0.18 |
| shoulder_pan | 3.026 | 0.18 |
| wrist_roll | 3.170 | 0.00 |
