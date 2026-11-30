# Task 27 — grading a move leg on achieved vs commanded Δz (2026-11-30)

* repo HEAD `8d384f65290c8a661f20bfd5dd6dacb8bded87cb`; sim on the BC-250 (CachyOS, MuJoCo EGL)
* matrix receipt: `reports/task27_lift_grading_20261130.json` (60 trials)
* **sim only**: no `/move` against the live service, no `/scan`, no gripper, no arm motion, no `robot-live` restart, no deploy, no push.

## 1. What changed

Diff `8d384f6..b77fa16`: `live/app.py` **+67 / −4** (67 insertions, 4 deletions), new `live/move_grading.py` (130 lines), `tests/test_task27_lift_grading.py` (137 lines), `live/tests/test_task27_lift_grading_app.py` (206 lines), two tools (244 + 245 lines).

| file | function | change |
| --- | --- | --- |
| `live/move_grading.py` (new, ~130 lines) | `leg_tolerance`, `grade_leg`, `min_fraction_error`, `min_dz_frac` | pure arithmetic: the achieved-vs-commanded report and the fraction refusal. No bridge, no MuJoCo. |
| `live/app.py` | `_move_locked` (mode `rel`) | `allowed = max(5.0, 0.6*|delta|*1000)` becomes `leg_tolerance(body, legacy_mm=that same value)`; with no new keys it is **the identical number**. Records `goal_mm`. |
| `live/app.py` | `_execute_target` | computes FK tip before/after from the stream's own `origin_deg`/`joints`, adds `achieved` to every move result, raises `GoalError` when `min_dz_frac` is missed. |
| `live/app.py` | `_stream_with_take_up` | returns the pre-move `origin_deg` so a two-leg take-up move is graded from where it started. |
| `live/app.py` | `GoalError` + `POST /move` | refusal carries the report: `409 {"error": ..., "achieved": {...}}`. Not a `StuckError`, so no recovery is attempted. |

Every existing guard is untouched: joint limits, wrist-roll window, keep-in, take-up planning, 409s, branch checks. The change grades motion; it does not bound it.

**Old behaviour by default:** `leg_tolerance({}, legacy_mm=X)` returns `(X, 3.0, False)` — the same acceptance budget and the same 3.0° approach gate — and `min_dz_frac` absent means no refusal. Requests that do not name the new keys get the old pass/fail plus one extra `achieved` key in the response.

## 2. Sim matrix — commanded vs achieved rel Δz

Poses (tip in board mm): `home` [-21.5, -35.3, 65.6]; `centre_0_0` [0.0, 0.2, 85.0]; `corner_115` [114.9, 115.0, 59.9].

Each leg: re-settle at the pose under gravity, measure the tip, run the real `Live.move({"mode":"rel","dz_mm":d})`, measure again. `legacy` = today's request; `new` = `tolerance_mm=1.0, min_dz_frac=0.75`. `refused` means the move raised (409); `ok` means it returned 200.

### profile `physics`

| pose | dz cmd | achieved dz | frac | legacy | new | new error |
| --- | ---: | ---: | ---: | --- | --- | --- |
| home | 2 | +1.3 | 0.65 | ok | refused | GoalError |
| home | 3 | +1.6 | 0.53 | ok | refused | GoalError |
| home | 5 | +3.6 | 0.72 | ok | refused | GoalError |
| home | 8 | +6.3 | 0.79 | ok | ok | — |
| home | 12 | +10.0 | 0.83 | ok | ok | — |
| centre_0_0 | 2 | +1.5 | 0.75 | ok | refused | GoalError |
| centre_0_0 | 3 | +3.0 | 1.00 | ok | ok | — |
| centre_0_0 | 5 | +4.4 | 0.88 | ok | ok | — |
| centre_0_0 | 8 | +7.1 | 0.89 | ok | ok | — |
| centre_0_0 | 12 | +10.9 | 0.91 | ok | ok | — |
| corner_115 | 2 | +1.5 | 0.75 | ok | refused | GoalError |
| corner_115 | 3 | +3.0 | 1.00 | ok | ok | — |
| corner_115 | 5 | +3.8 | 0.76 | ok | ok | — |
| corner_115 | 8 | +7.4 | 0.93 | ok | ok | — |
| corner_115 | 12 | +11.5 | 0.96 | ok | ok | — |

* legacy accepted **0** legs that achieved < 50 % of the command and **3** that achieved < 75 %; the graded rule refused **5** of 15 legs.

### profile `physics_deadband25`

| pose | dz cmd | achieved dz | frac | legacy | new | new error |
| --- | ---: | ---: | ---: | --- | --- | --- |
| home | 2 | +1.7 | 0.85 | ok | ok | — |
| home | 3 | +2.2 | 0.73 | ok | refused | GoalError |
| home | 5 | +7.6 | 1.52 | ok | ok | — |
| home | 8 | +22.2 | 2.77 | ok | ok | — |
| home | 12 | +3.3 | 0.28 | ok | refused | GoalError |
| centre_0_0 | 2 | +1.3 | 0.65 | ok | refused | GoalError |
| centre_0_0 | 3 | +7.4 | 2.47 | ok | ok | — |
| centre_0_0 | 5 | +7.0 | 1.40 | ok | ok | — |
| centre_0_0 | 8 | +8.2 | 1.02 | ok | ok | — |
| centre_0_0 | 12 | +13.8 | 1.15 | ok | ok | — |
| corner_115 | 2 | +1.3 | 0.65 | ok | refused | GoalError |
| corner_115 | 3 | +7.4 | 2.47 | ok | ok | — |
| corner_115 | 5 | +0.0 | 0.00 | ok | refused | GoalError |
| corner_115 | 8 | +2.5 | 0.31 | ok | refused | GoalError |
| corner_115 | 12 | +7.4 | 0.62 | ok | refused | GoalError |

* The deadband profile is the rig's measured 2.5 deg directional deadband stacked on the same physics; its *magnitudes* are not a hardware prediction (a 3.5 deg take-up overshoot can go uncorrected inside the deadband, which is why some legs over-shoot). It exists to show the acceptance rule against legs that do not track their command - which is what the hardware does.

* legacy accepted **3** legs that achieved < 50 % of the command and **7** that achieved < 75 %; the graded rule refused **7** of 15 legs.

## 3. Hardware replay — Stage 2 receipt re-graded

The Stage 2 physical run recorded `tip_board_mm` per `rel` leg. Those legs are the measured instance of the problem, so they are re-graded here with the new arithmetic (no new hardware motion).

| handoff | square | leg | commanded (x,y,z) | achieved (x,y,z) | frac dz | legacy | new |
| ---: | --- | ---: | --- | --- | ---: | --- | --- |
| 1 | e5 | 1 | [-1.43, 11.915, 2.0] | [-0.9, 12.8, -4.4] | -2.20 | ok (200) | refused |
| 2 | d5 | 1 | [-7.93, 9.007, 2.0] | [-7.3, 10.3, -4.4] | -2.20 | ok (200) | refused |
| 2 | d5 | 3 | [-9.3, 7.2, 2.0] | [-7.7, 10.0, -2.5] | -1.25 | ok (200) | refused |
| 3 | e5 | 1 | [-1.447, 11.912, 2.0] | [-0.9, 12.7, -4.2] | -2.10 | ok (200) | refused |

* commanded dz legs recorded: **4**; achieved < 50 % of the dz command: **4**; refused by the graded rule: **4**.
* The lift primitive (three commanded `rel dz +5` legs, +15 mm asked) measured: 121.2 → 96.8 mm (-24.4); 121.6 → 101.9 mm (-19.7); 120.8 → 96.7 mm (-24.1). Under the graded rule that primitive is a refusal, which is the correct grade.

## 4. Tests

* `tests/test_task27_lift_grading.py` — 13 tests (pure arithmetic): legacy budget == today's, tolerance smaller than the step, achieved-vs-commanded, downward/no-motion grading, refusal path, validation, default preserves old behaviour.
* `live/tests/test_task27_lift_grading_app.py` — 6 tests (app plumbing): `achieved` on every result, old keys intact, `GoalError` with the report, acceptance when the fraction is met, the non-`rel` grading basis, `min_dz_frac` outside `rel` is a 400. 19 passed.

Full suite (`robot-arm-sim test (tests/)`): **360 passed, 1 failed, 43 skipped** in 87.5 s. The single failure is `tests/test_board_registration.py::test_registration_recovers_the_nominal_board` (edge_score 0.39297 vs > 0.4). It is **pre-existing**: identical failure in a detached git worktree at 8d384f6; the module imports only chess_sim. Nothing in this change imports that module.

crowded-v3: `crowded-v3`, 25 cases — tests/test_incidents.py::test_suite_cases_are_distinct_and_parseable passed. tests/test_dual.py crowded + CAD-knight regressions skipped (private tool pack absent); reported, not re-qualified. live/tests is outside the launcher's testpaths; the Task 27 app tests were run explicitly with pytest.

## 5. Deploy recommendation

Safe to deploy as written: the default path is numerically identical to today's (`leg_tolerance` returns the old budget when no key is sent, and `min_dz_frac` is opt-in), every guard is untouched, and the only visible addition on an existing request is an `achieved` block. Deploy it **with** callers that actually pass `tolerance_mm` and `min_dz_frac` — the rule is only as strict as the request. Recommended first caller: the lift ladder (`rel dz +5` legs) with `tolerance_mm: 1.0, min_dz_frac: 0.75`, because §3 shows the measured legs at that size achieve negative fractions and are refused. Not recommended: making `min_dz_frac` a default. An over-shoot is not refused by this change (only a short/down leg is), and defaulting a fraction would fail legs that legitimately overshoot while the take-up primitive settles.

