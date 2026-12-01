# #24 re-run — Stage 5 descent on the 2026-11-30 capture path

2026-11-30. `tools/stage5_recheck.py`. Same experiment as the original: squares
h8, g8, a1, b2, d4, e4; 14-step geometric ladder from 113.3 mm tip; same targets;
same closed-loop decision logic (`geometric_ladder`, `stop_rule`, `next_command_z`);
same metrology (`measure_grid5`, `pitch_policy=stage4_first`); same gates.

**Only the camera changed** — `wrist_landscape`, fovy 35.6995 (**f 745.29**) instead
of `Camera.WRIST`, fovy 47.0 (**f 552.0**), board from `live/board.json`.

## Verdict — FAIL, and worse than before

| gate | original | re-run | change |
|---|---|---|---|
| A1 coverage | FAIL — 2 missing | **FAIL — 25 missing** | much worse |
| A2 accuracy | FAIL — p95 0.69, max 7.93 | **FAIL — p95 1.362, max 5.275** | p95 worse, max better |
| A3 grasp band | PASS — worst 2.022 | **FAIL — 3 squares have no final estimate** | worse |
| B5 landing | FAIL — 1 abort | **FAIL — 2 aborts, worst +75.27 mm** | worse |
| B6 under-drive | PASS | **PASS — 0.031 mm below** | same |

## Per square (Phase A)

| square | pass | n | p50 | p95 | max | missing steps |
|---|---|---|---|---|---|---|
| h8 | clean | **1/14** | 1.49 | 1.49 | 1.49 | 1-13 |
| h8 | distorted | **1/14** | 1.58 | 1.58 | 1.58 | 1-13 |
| g8 | clean | **2/14** | 0.71 | 0.65 | 0.77 | 1,2,4-13 |
| g8 | distorted | **2/14** | 1.28 | 0.47 | 2.08 | 1,2,4-13 |
| a1 | clean | 13/14 | 1.08 | 1.31 | 1.55 | 13 |
| a1 | distorted | 14/14 | 0.75 | 1.33 | 5.28 | - |
| b2 | clean | 14/14 | 0.23 | 0.41 | 0.46 | - |
| b2 | distorted | 14/14 | 0.16 | 0.52 | 0.67 | - |
| d4 | clean | 14/14 | 0.08 | 0.54 | 0.59 | - |
| d4 | distorted | 14/14 | 0.13 | 1.06 | 1.62 | - |
| e4 | clean | 14/14 | 0.08 | 0.53 | 0.53 | - |
| e4 | distorted | 14/14 | 0.20 | 0.47 | 0.47 | - |

## Phase B (closed loop, all six squares)

| square | target | true landing | error | stop reason | steps |
|---|---|---|---|---|---|
| h8 | 10.6 | 85.87 | **+75.27** | no_estimate_after_2_retries | 6 |
| g8 | 18.5 | 36.72 | **+18.22** | no_estimate_after_2_retries | 5 |
| a1 | 10.6 | 11.23 | +0.63 | estimated_at_or_below_target | 18 |
| b2 | 22.4 | 22.37 | -0.03 | exhausted_max_descent_steps | 40 |
| d4 | 16.0 | 16.02 | +0.02 | exhausted_max_descent_steps | 40 |
| e4 | 16.0 | 16.34 | +0.34 | exhausted_max_descent_steps | 40 |

## Why it got worse — and it is not a code regression

The old run rendered at f 552 (fovy 47.0). The capture path renders at f 745.29
(fovy 35.6995). Horizontal field of view and the board width visible at the ladder
top (camera ~199 mm above the face):

| lens | fovx | board width visible at 199 mm |
|---|---|---|
| old, f 552 (fovy 47.0) | 60.2 deg | **230.8 mm** |
| capture path, f 745.29 (fovy 35.6995) | 46.5 deg | **170.9 mm** |

The playing field is 224 mm. So **the old lens could see the whole board at the top
of the ladder and the real one cannot** — 171 mm of a 224 mm field. The far corners
(h8, g8) are the first to fall out of frame, which is exactly where the coverage
collapsed.

The original Stage 5 result was therefore **flattered by the wrong lens**: its
"2 missing" looked like a near-miss when the correct lens loses 25.

This is the same long-range regime #39 tracks (`a8` at camera 215 mm: 4 lattice
intersections, needs 6). #24 is its closed-loop symptom.

## Harness note (mine, disclosed)

The first Phase B pass recorded nothing for b2, d4 and e4: the loop hit its
40-step bound with the estimate hovering just above target and exited without an
entry, so B5 was briefly computed on 3 of 6 squares. Fixed — exhaustion is now a
recorded outcome — and Phase B was re-run for all six. The table above is the
corrected run.

## What this means

- Stage 5's FAIL stands, and the failure is **larger** than recorded, not smaller.
- The remedy is not a Stage 5 change. Either the ladder starts lower (the arm can
  hold ~150 mm tip at most squares; h8 caps at 130 mm), or the long-range lattice
  fix in #39 lands first.
- A1/A2/A3 quote the phase-A run; the phase-B-only JSON carries vacuous A gates
  because it has no ladder rows. Both files are kept.

Receipts: `stage5_recheck_20261130.json` (phase A+B), `stage5_recheck_phaseB_20261130.json`.
