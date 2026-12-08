# Task #53 — wrist-roll continuity in the live mink `solve_tip` multi-start

**Question.** On a warm height descent (tip 120 → 10 mm, 10 mm steps) the mink
console path (`MoveSolver.solve_tip`) flipped wrist_roll 43.215 → 155.385 deg
at 110 mm — a 112.17 deg step with no IK reason for it. Is that the QP, or the
roll start selection — and can selection prefer continuity without costing IK
accuracy or changing the `least_squares` path?

**Host.** BC-250 `cachyos-x8664`, `/home/brian/robot-arm-sim`, base HEAD
`94e1be2`, 509 pre-existing dirty paths, `.venv` Python 3.11.18, MuJoCo 3.17.0,
`MUJOCO_GL=egl`. Simulation / CPU maths only. No bridge, no `/move`, no `/jog`,
no `/recover`, no Pi, no servo, no gripper, no Docker, no `live_config.json`
change.

## Where the defect actually is

The task brief says `live/mink_arm.py::_solve_multi_goal`. There is no such
method there: `_solve_multi_goal` and `solve_tip` live in **`live/solver.py`**.
`live/mink_arm.py` owns the model, FK and the single-goal `MinkArm.solve`.
Changes are split accordingly: selection + previous-solution plumbing in
`live/solver.py`, the roll regulariser in `live/mink_arm.py`, and one keyword
at the `/move` call in `live/app.py`.

Two measured facts set the design:

1. **One multi-start call does not choose a roll branch by cost — it chooses by
   numerical noise.** At c3 / 110 mm the four candidates were
   `43.362 / 155.385 / 133.362 / -46.638` deg with tip errors
   `0.39 / 0.39 / 0.39 / 0.39` mm and costs `0.0003904 / 0.0003896 / 0.0003904
   / 0.0003904` m. The 180-degree branch won by 0.0008 mm — 0.8 µm. That is the
   strict `<` in the original loop, not a better solution.
2. **The QP itself does not hold the roll.** `So101Ik` constrains position and
   the approach axis only; wrist_roll is the last arm DOF, coupled to the tip
   position only by the tip's small offset. Left unregularised, the QP left the
   seed by 0–28.6 deg from one 10 mm step to the next (e4, pre-fix). So
   candidate selection alone can remove the *branch flip* but not the residual
   drift; e4 still stepped 28.648 deg after a continuity-only selection pass.

## The rule, as implemented

`MoveSolver.solve_tip(..., prev_deg=None)`.

* **No `prev_deg`** — `_solve_multi_goal` runs the original loop byte for byte:
  deltas `(0, 180, 90, -90)`, first candidate inside 4 mm / 3 deg, else the
  cheapest. No result key is added. Existing callers and receipts keep their
  meaning.
* **With `prev_deg`** — the candidate set is unchanged, but
  `MinkArm.solve` adds a weak posture pull (`ROLL_FOLLOW_COST = 0.3`) on the
  wrist-roll DOF toward the previous roll, and `_solve_multi_goal` then picks,
  among candidates within `CONTINUITY_MM = 0.25` mm and
  `CONTINUITY_DEG = 0.25` deg of the best candidate, the wrist roll closest to
  `prev_deg`. Escalation over seeds/spans (`_solve_tip_mink`) applies the same
  choice across attempts, in score units (`CONTINUITY_SCORE = 0.25 + 15·0.25`
  mm-equivalent). A branch that is genuinely more accurate still wins: the
  band is ±0.25, not the 5 mm escalation gate.
* The result gains a `continuity` dict **only** when `prev_deg` was supplied:
  previous roll, chosen roll delta, chosen/best cost, cost margin in mm, number
  of candidates, how many were in band, and the escalation attempt count. A
  receipt can therefore show why the branch was picked.
* `live/app.py` passes `prev_deg=start` at the `/move` xyz `solve_tip` call —
  `start` is the bridge's measured posture, i.e. the last executed solution.
  `least_squares` ignores the keyword (its branch in `MoveSolver.solve_tip` is
  untouched).

The roll pull is a soft QP weight, not a clamp or a post-hoc rewrite: position
and approach tasks still own the pose, the solution is the QP's own, and its
IK error is measured exactly as before.

## Before / after — c3, warm console sweep (`solve_tip`)

| tip mm | BEFORE roll | Δ° | IK mm | app° | starts | AFTER roll | Δ° | IK mm | app° | starts |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | 43.215 | — | 0.32 | 11.645 | 4 | 22.246 | — | 0.34 | 11.640 | 4 |
| 110 | 155.385 | **112.17** | 0.39 | 8.404 | 4 | 22.246 | **0.000** | 0.25 | 8.415 | 4 |
| 100 | 155.385 | 0.000 | 0.36 | 5.215 | 4 | 22.247 | 0.001 | 0.16 | 5.280 | 4 |
| 90 | 154.254 | 1.131 | 0.32 | 2.110 | 1 | 22.265 | 0.018 | 0.32 | 2.116 | 4 |
| 80 | 154.198 | 0.056 | 0.29 | 0.120 | 1 | 22.277 | 0.012 | 0.29 | 0.120 | 4 |
| 70 | 154.195 | 0.003 | 0.39 | 0.120 | 1 | 22.277 | 0.000 | 0.39 | 0.120 | 4 |
| 60 | 154.120 | 0.075 | 0.36 | 0.121 | 1 | 22.277 | 0.000 | 0.36 | 0.121 | 4 |
| 50 | 154.191 | 0.071 | 0.35 | 0.121 | 1 | 22.277 | 0.000 | 0.35 | 0.121 | 4 |
| 40 | 154.195 | 0.004 | 0.34 | 0.122 | 1 | 22.277 | 0.000 | 0.34 | 0.122 | 4 |
| 30 | 154.195 | 0.000 | 0.33 | 0.122 | 1 | 22.277 | 0.000 | 0.33 | 0.122 | 4 |
| 20 | 154.195 | 0.000 | 0.32 | 0.123 | 1 | 22.277 | 0.000 | 0.32 | 0.123 | 4 |
| 10 | 154.195 | 0.000 | 0.32 | 0.123 | 1 | 22.277 | 0.000 | 0.32 | 0.123 | 4 |

Max roll step **112.17 → 0.018 deg**; max IK error 0.39 → 0.39 mm; max approach
error 11.645 → 11.640 deg.

## Before / after — e4 (second square, to rule out a c3-specific start set)

| tip mm | BEFORE roll | Δ° | IK mm | app° | AFTER roll | Δ° | IK mm | app° |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | 125.469 | — | 0.47 | 12.487 | 22.350 | — | 0.47 | 12.487 |
| 110 | 33.697 | **91.772** | 0.42 | 8.390 | 22.367 | 0.017 | 0.56 | 8.520 |
| 100 | −60.302 | **93.999** | 0.40 | 4.299 | 22.116 | 0.251 | 0.40 | 4.303 |
| 90 | −75.324 | 15.022 | 0.37 | 1.296 | 21.864 | 0.252 | 0.37 | 1.296 |
| 80 | −64.872 | 10.452 | 0.37 | 1.324 | 21.864 | 0.000 | 0.37 | 1.302 |
| 70 | −93.520 | 28.648 | 0.36 | 1.460 | 21.864 | 0.000 | 0.37 | 1.309 |
| 60 | −64.872 | 28.648 | 0.38 | 1.471 | 21.864 | 0.000 | 0.37 | 1.316 |
| 50 | −93.520 | 28.648 | 0.37 | 1.476 | 21.864 | 0.000 | 0.37 | 1.323 |
| 40 | −64.872 | 28.648 | 0.39 | 1.487 | 21.864 | 0.000 | 0.38 | 1.330 |
| 30 | −93.520 | 28.648 | 0.38 | 1.491 | 21.864 | 0.000 | 0.38 | 1.337 |
| 20 | −64.872 | 28.648 | 0.42 | 1.502 | 21.864 | 0.000 | 0.38 | 1.344 |
| 10 | −93.520 | 28.648 | 0.39 | 1.507 | 21.864 | 0.000 | 0.38 | 1.351 |

Max roll step **93.999 → 0.252 deg**; max IK error 0.47 → 0.56 mm; max approach
error 12.487 → 12.487 deg. (The 0.14 mm at 110 mm is a different null-space
point, well inside the 1.03 mm bar.)

"Before" is the same script on the unmodified tree (`change_present: false`);
its no-`prev_deg` column is identical to `reports/task38_solver_compare.json`.

## Why 0.3 for the roll pull

The same c3/e4 sweep with only the continuity selection (no roll pull) still
stepped 3.184 / 28.648 deg: selection cannot fix a QP that moves the roll. The
pull was calibrated on that same measurement:

| `ROLL_FOLLOW_COST` | c3 max roll step° | e4 max roll step° | c3/e4 max IK mm |
|---:|---:|---:|---:|
| 0.003 (≡ `POSTURE_COST`) | 2.862 | 28.648 | 0.39 / 0.42 |
| 0.03 | 0.858 | 9.492 | 0.39 / 0.43 |
| 0.1 | 0.131 | 2.010 | 0.59 / 0.44 |
| **0.3 (chosen)** | **0.018** | **0.252** | **0.39 / 0.56** |
| 1.0 | 0.002 | 0.024 | 0.39 / 0.56 |
| 3.0 | 0.000 | 0.003 | 0.39 / 0.47 |

0.3 is the smallest weight that clears the 2 deg bar on both squares with a
comfortable margin; above it the pull approaches a pin without buying accuracy.

Accuracy did not degrade on a wider grid (a1/h1/a8/h8/c3/e4/d5 × 120/80/40/10,
home prev, legacy vs continuity): all tip errors ≤ 0.95 mm except the two
already-unreachable home-seeded h8 rows (22.89 mm at 120 mm both ways, 7.96 →
6.78 mm at 80 mm); the far-corner a8 rows actually improved slightly
(0.99/1.15/1.47 → 0.77/0.76/0.74 mm).

## Aim

`tools/task35_aim_rerun.py --square c3 --warm-start` (the #35 capture path, the
source of the warm 12/12): **12/12 in square, median 1.62 px**, per-step numbers
identical to the warm rows in `reports/task38_aim_sweep.json`. That path runs
`chess_sim.ik.So101Ik` in the review scene and is untouched by this change; the
check is a no-regression gate, not evidence about mink aim.

## Acceptance

1. **Warm c3, no step-to-step roll change > 2 deg — PASS.** 112.17 → 0.018 deg.
   IK error max 0.39 mm (≤ 1.03) and approach error max 11.640 deg (baseline
   11.645). Aim warm 12/12, unchanged. **PASS.**
2. **Same check on e4 — PASS.** 93.999 → 0.252 deg, IK max 0.56 mm (≤ 1.03).
   So this was not a c3-specific start set.
3. **`least_squares` baseline byte-identical — PASS.** All four policies
   (`home`, `warm`, `console_home`, `console_warm`) recomputed from
   `tools/task38_solver_compare.py`'s own row functions and compared dict-for-dict
   with `reports/task38_solver_compare.json`: 0 diffs. The no-`prev_deg` mink
   warm console table is also byte-identical (0 diffs), so callers that do not
   opt in keep today's numbers.
4. **Existing relevant tests — PASS for the solver surface; suite-wide runs are
   blocked by a pre-existing EGL crash.** New
   `live/tests/test_solver_continuity.py` 4/4. `live/tests/test_protocol.py`
   19/19, `test_camera_yaw.py` 12/12, `test_tip_convention.py` 3/4,
   `test_backlash_take_up.py` 8/9, `tests/test_layout_search.py` 5 pass 1 skip.
   The two failures (`test_solver_and_guard_agree_mid_sequence`,
   `test_the_command_sequence_overshoots_then_lands_on_the_target`) reproduce
   identically with `git show HEAD:live/{solver,mink_arm,app}.py` restored, so
   they are pre-existing, not caused by this change.

   The whole `tests/` and `live/tests/` directories cannot complete on this
   host in this session: both abort (`SIGABRT`, core dumped) inside
   `mujoco/rendering/classic/renderer.py:92` via `chess_sim/env.py:708 render`
   (`tests/test_board_registration.py`, `live/tests/test_scan_controller.py`),
   and `live/tests/test_recovery.py` errors on a `ROBOT_PIECE_ASSETS` pack
   mismatch. `tests/` reached 13 % (81 run, 3 failed) before the abort. None of
   those files imports a changed module, and no render path was touched. This
   is reported as an environment blocker, not worked around.
5. **Real-arm consequence — NOT PROVEN.** No gravity, backlash, servo settle or
   Pi/bridge check was run; mink is not the live default
   (`live_config.json` says `ik_solver: least_squares`), so nothing about today's
   live behaviour changed.

## What this does NOT prove

* It is a **kinematic plan**, not a motion: a 0.018 deg planned roll step does
  not prove the wrist settles there under gravity or backlash, and no servo,
  bridge or Pi was involved.
* mink is **not** the live default. Turning it on is a separate decision; this
  report only makes the mink console path continuous when a previous solution is
  supplied.
* The roll is now **regularised** toward the previous roll with a soft weight.
  On a target that genuinely needs a far roll the QP can still move it, but that
  trade was measured only on two squares (c3, e4) plus the accuracy grid above,
  not over all 64 squares.
* The 12/12 aim figure belongs to the sim `So101Ik` path; it says the fix did not
  disturb the harness, not that mink aims better.
* The `continuity` block is new output; no downstream receipt consumer was
  audited for extra-key tolerance.

## Reproduce

```bash
ssh cachyos
cd /home/brian/robot-arm-sim && source .venv/bin/activate

# before/after tables, both squares, plus the LS + no-prev mink identity checks
python tools/task53_mink_roll.py --label before \
    --out reports/task53_mink_roll_before.json     # on the pre-fix tree
python tools/task53_mink_roll.py --label after \
    --out reports/task53_mink_roll_after.json      # on this tree

# deliverable json (summary + acceptance)
python tools/task53_mink_roll.py --merge \
    reports/task53_mink_roll_before.json reports/task53_mink_roll_after.json \
    --out reports/task53_mink_roll_20261208.json

# aim no-regression (warm = 12/12 baseline)
python tools/task35_aim_rerun.py --square c3 --warm-start --out /tmp/task53_aim_c3

# tests
python -m pytest -q live/tests/test_solver_continuity.py
python -m pytest -q tests/test_layout_search.py
```

## Files


* `live/solver.py` — continuity selection, `prev_deg` plumbing, `continuity`
  result block.
* `live/mink_arm.py` — `ROLL_FOLLOW_COST`, weak wrist-roll pull in
  `_solve_with_roll_target`; `MinkArm.solve` gains `roll_target_deg`.
* `live/app.py` — `/move` xyz passes `prev_deg=start`.
* `live/tests/test_solver_continuity.py` — new hermetic regression (4 tests).
* `tools/task53_mink_roll.py` — the measurement/merge tool above.
* `reports/task53_mink_roll_20261208.md`, `reports/task53_mink_roll_20261208.json`
  (plus the `*_before` / `*_after` runs it merges).

**Commit (code + reports).** `867afad` — `task53: keep the mink solve_tip
wrist roll continuous`, on base HEAD `94e1be2`. Local only, not pushed. (This
hash line itself lands in the immediately following `task53: record the commit
hash` commit, so the deliverable names the code commit exactly.)
