
## 9. Close to 5/5 — FK-driven bounded rel with small sag compensation (2026-11-28)

Continuation of Stage 1 only. Head at run time `0720298` (base unchanged), Pi
bridge `REMOTE` / armed / no fault at every run, BC-250 in CachyOS, runner env
as in §1. No stage 2/3, no gripper actuation, no calibration/board/rig edits,
no containers, no push. The 3.0 mm true-FK gate and all safety stops were
declared before each run; nothing was weakened or tuned after a pass.

### 9.1 Tool changes (verified, local commit only)

- `tools/stage1_homing_irl.py`: new CLI options `--max-step-mm`, `--sag-comp-mm`,
  `--dz-every-legs`, `--drive-fk`, `--min-ids`, `--rms-gate-px`,
  `--sense-retries`, and `--declare` (the declaration string is written into
  the receipt). `correction()` now takes `max_step_mm`. `--drive-fk` commands
  the **true-FK residual** (`S - tip_xy`) instead of the PnP gaze residual, with
  PnP still required as a gate-passing measurement (ids/rms). Sag compensation
  is a small `rel dz` on a declared cadence. Fixed a lost-detection receipt
  crash (`last_fk_tip()` now falls back to the last true-FK tip).
- `tests/test_stage1_homing_options.py`: 6 new deterministic tests (step caps,
  bounded overshoot, sag schedule, lost-detection fallback, unchanged 3 mm
  gate / 5° branch limit). New tests + `test_stage1_converge.py`: **13 passed**.
  Full suite: **326 collected, 302 passed, 22 skipped, 2 failed in 168.89 s**
  (junit `tests=326 failures=2 skipped=22 errors=0`). The two failures are the
  same pre-existing `test_dual::test_legacy_fixture_both_arms_physically_lift_and_place`
  and `test_wrist_scan_runner::test_runner_registers_and_labels_a_sim_board`;
  no new failure and none silenced.

### 9.2 Configurations tried (all declared before run)

| id | config (all use gain 1.0, overshoot OFF, true-FK 3.0 mm gate) | result |
| --- | --- | --- |
| dry A | cap 10 mm, dz +2 every 2nd leg, 6 iters | dry only: all legs clearance/branch clean, 0 409 |
| dry B | cap 10 mm, dz +3 every leg, 10 iters | dry only: 50 legs preflight clean, 0 409 |
| C1 | cap 10 mm, dz +2 every 2nd leg, cap 6, z-drift 25 | **2/5** |
| C2 | cap 12 mm, dz +2 every 2nd leg, cap 10, z-drift 30 | aborted mid-run on a lost frame (receipt writer bug, now fixed); partial: e5 2.62 PASS, d5 13.30 FAIL, f5 abandoned |
| C3 | cap 8 mm, dz +2 every 2nd leg, cap 10, z-drift 32 | **1/5** |
| dry C | `--drive-fk`, cap 12, dz +2 every 2nd, ids>=3, 8 iters | dry only: 40 legs preflight clean, 0 409 |
| C4 | `--drive-fk`, cap 12, dz +2 every 2nd, ids>=3, cap 8, z-drift 32 | partial **3/5** (e5 0.41, d5 2.27, f5 1.70 PASS; e4/e6 stopped on transient sense failures) |
| **C5** | same as C4 + 6 frame retries + 2 no-motion measurement retries | **5/5** |
| **C6 confirm** | identical to C5, declared as repeatability run | **5/5** |

Stop rule in C4/C5/C6: stop on lost-after-retries, z-drift > 32 mm, HTTP 409,
fault, or >5° roll-branch change. No gripper field in any move; bridge gripper
50.29 before and after every run; arm homed at end of every completed run.

### 9.3 C1 / C3 full numbers (cap-limited, for the record)

C1 `reports/stage1_homing_irl_sag10_20261128.json`:
before [37.95, 49.22, 44.74, 11.01, 65.89] -> after [5.37, 5.31, **1.88**, **0.71**, 6.24] mm,
iterations [6,6,4,1,6], pass 2/5, 0 409, 0 branch changes. Cap-limited targets
reached 3.85-6.24 mm; f5 and e4 passed.

C3 `reports/stage1_homing_irl_step8_sag2_20261128.json`:
before [38.06, 49.27, 44.32, 9.93, 65.92] -> after [7.80, 11.61, 8.57, **0.90**, 65.92] mm,
iterations [10,10,10,1,1], pass 1/5, 0 409, 0 branch changes. Smaller steps
slowed convergence (65 mm targets exhausted the cap) and e6 lost detection.
Sag compensation alone was not the fix.

### 9.4 C5 - first 5/5 (receipt `reports/stage1_homing_irl_fk2_20261128.json`)

Offset (10/10 gate-passing frames): median **(41.88, -49.43) mm**.

| square | target mm | before mm | after mm | iters | status | pass <=3.0 | 409 | branch |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| e5 | (14,14) | 36.99 | **1.12** | 3 | converged | YES | 0 | 0 |
| d5 | (-14,14) | 49.46 | **2.69** | 4 | converged | YES | 0 | 0 |
| f5 | (42,14) | 44.99 | **2.20** | 4 | converged | YES | 0 | 0 |
| e4 | (14,-14) | 10.74 | **2.20** | 1 | converged | YES | 0 | 0 |
| e6 | (14,42) | 65.42 | **2.12** | 5 | converged | YES | 0 | 0 |

Final measurement detail (ids, rms px, tip z mm): e5 `[26,27,30,35]` 3.83 z 108.9;
d5 `[26,29,30]` 2.04 z 108.5; f5 `[22,27,30,31]` 3.90 z 107.4;
e4 `[22,23,26,27]` 3.04 z 116.0; e6 `[26,30,34,35]` 3.85 z 98.4.
All 17 executed correction legs: dz +2 on every 2nd leg, 0 elsewhere;
every leg printed, dry-run, clearance-checked (all `clear: true`), roll +0.09
throughout; zero z-drift stops. Before distribution 36.99-65.42 mm; after
1.12-2.69 mm (max 2.69, median 2.20).

### 9.5 C6 confirmation - repeat 5/5 (receipt `reports/stage1_homing_irl_fk2_confirm_20261128.json`)

before [37.50, 49.27, 44.83, 10.83, 66.02] -> after
[1.51, 2.22, 2.12, 1.24, 0.54] mm, iterations [3,4,4,1,6], **5/5 pass**,
0 409, 0 branch changes. Every target converged twice, including the two
previous failure cases f5 (2.20 then 2.12) and e6 (2.12 then 0.54).

### 9.6 Verdict

**Stage 1 gate MET: 5/5 at the pre-declared 3.0 mm true-FK gate, reproduced
in two consecutive runs.** The change that did it: drive the bounded `rel`
correction from the **true-FK residual** (not the PnP gaze residual) while
requiring a gate-passing marker solve, with a small declared +2 mm sag nudge
every second leg, a 12 mm step cap and retry robustness for transient frames.
This directly addresses both measured causes: PnP/FK disagreement at edge
squares (f5: PnP 2.03 mm vs FK 12.09 mm in the old run) and per-leg sag.
The result generalizes across the five fixed targets in two independent runs;
it is not a claim for other poses or for piece detection/grasping.

Final physical state: arm homed (`FK tip [17.9, -23.8, 121.0] mm`, 29.7 mm
lateral, inside the 50 mm gate), bridge `REMOTE`/armed/no fault, roll +0.09°,
gripper 50.29 throughout. Stage 2 (ACT) and Stage 3 (general hand-eye) were
not started.
