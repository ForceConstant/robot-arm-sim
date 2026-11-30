# Task #25 — one resolver for every rig consumer (2026-11-30)

Code and tests only: nothing deployed, `robot-live` not restarted, no arm motion,
no live `/move` or `/scan`, nothing pushed. Work done on the BC-250 in
`/home/brian/robot-arm-sim` at HEAD `b869649`.

**Profile identity**

| | |
|---|---|
| profile | `bc250-chess-5y-reference`, revision 1 |
| canonical sha256 before this task | `544d3f55da2d3febbe1d89c148c7543ba699add61080820c6d773e5063703b45` |
| canonical sha256 after this task | `a6d300925700e01891cd6cd8e47ba6958159138383f669a17ba8cfc8ea9ed9c8` |
| file sha256 after | `86b10b819edce86eb8fadcd0c361a2d65cd1b2e58c5c647638fb4639be3ec199` |

The canonical hash moved because two values that scenes already compiled with
(`capture.bench_calibration.fovy_model_deg = 32.1445` and
`capture.comparison_fovy_deg = 35.6995`) are now **declared in the profile**
instead of living as literals in `chess_sim/scene.py`. No calibration value
changed: a full JSON value diff after regenerating the profile reports only
those two `ADDED` lines and no `CHANGED` lines, and `mount_gap_mm 158.745 /
parked_tip_mm 84.533` re-measured to the same numbers.

The `#32` receipts in `reports/task32_*` were **not touched**; they now name the
superseded revision, as a receipt should. If you would rather freeze the `#32`
hash, the revert is to move those two constants back into `chess_sim/rig.py` as
declared constants — the trade-off is that the profile stops being the single
declared source for them. I chose the profile because that is what "declare it"
means, and said so here rather than quietly forking the number.

---

## 1. Consumer trace

52 consumers found, in `reports/task25_consumer_map.json` (machine-readable) and
the table below. Counts: **33 routed**, **11 bypass (named, F-01…F-11)**,
**8 session (record-only)**.

* `routed` — the consumer now asks `chess_sim.rig` (or a module that does) and
  cannot invent a value. It also cannot silently resolve to a default: an unset
  environment is resolved as the labelled stock fallback with `static_ok: false`.
* `bypass` — still reads a literal or a file directly. Each one carries the
  measured distance from the profile value and the trade-off of routing it.
* `session` — board pose, wrist zero, home/recovery pose, aim/tip-centre and the
  per-run overlay focal. Recorded in the run header, never enforced.

Every `file:line` in the JSON is *derived* by locating the token, and
`tests/test_rig_profile_contract.py::test_every_consumer_map_entry_points_at_its_real_token`
re-verifies it, so the map cannot rot silently.

| id | file:line | reads | actual source | status | drives |
|---|---|---|---|---|---|
| SC-01 | `chess_sim/scene.py:93` | capture.camera_source | committed profile (env override = declared experiment) | routed | rendering |
| SC-02 | `chess_sim/scene.py:101` | capture.fovy_deg | committed profile | routed | rendering |
| SC-03 | `chess_sim/scene.py:114` | capture.comparison_fovy_deg | committed profile | routed | rendering (comparison only) |
| SC-04 | `chess_sim/scene.py:85` | capture.bench_calibration.fovy_model_deg | committed profile | routed | rendering |
| SC-05 | `chess_sim/scene.py:494` | capture.camera_in_tool (via tool_reference frame map) | committed profile + tool_reference | routed | rendering |
| SC-06 | `chess_sim/scene.py:81` | 4c calibrated mount (legacy copy) | hardcoded literal in scene.py | bypass | rendering (4c branch only) |
| SC-07 | `chess_sim/scene.py:513` | capture.fovy_deg / model fovy | committed profile | routed | rendering |
| SC-08 | `chess_sim/scene.py:529` | capture.comparison_fovy_deg | committed profile | routed | rendering (comparison only) |
| GR-01 | `chess_sim/gripper.py:20` | tool.gripper | committed profile (env override = declared experiment) | routed | rendering + physics + IK |
| GR-02 | `chess_sim/gripper.py:22` | tool.asset_pack | committed profile (env override = declared experiment) | routed | rendering + physics |
| GR-03 | `chess_sim/gripper.py:23` | pack profile.json (gaps, tip reach, jaw joints) | gitignored pack file | routed | physics + IK |
| GR-04 | `chess_sim/gripper.py:27` | stock jaw gap calibration | hardcoded literal | bypass | physics (stock tool only) |
| TF-01 | `live/tip_frame.py:43` | tool.tool_frame_table.stock_tip_m | hardcoded literal equal to the profile | bypass | live motion (stock only) |
| TF-02 | `live/tip_frame.py:115` | tool.tip_in_chain_m | live/tool_tip.json stamp, hash-pinned in the profile | routed | live motion |
| CF-01 | `chess_sim/config.py:147` | tip-referenced target lift | hardcoded literal | bypass | sim IK / tools |
| CF-02 | `chess_sim/config.py:134` | board.square_m | committed profile | routed | rendering + physics + reach |
| CF-03 | `chess_sim/config.py:135` | board.border_mm | committed profile | routed | rendering + physics |
| CF-04 | `chess_sim/config.py:136` | board.thickness_mm | committed profile | routed | rendering + physics |
| BT-01 | `chess_sim/board_target.py:28` | board.square_mm | committed profile | routed | inference |
| BT-02 | `chess_sim/board_target.py:42` | capture.camera_in_tool | calibration file named in the profile | routed | inference |
| CH-01 | `chess_sim/charuco_face.py:26` | board.square_mm + 20 mm printed marker | committed profile + printed marker size | routed | rendering (texture) + inference |
| CH-02 | `chess_sim/charuco_face.py:56` | board.square_mm | committed profile | routed | inference |
| CH-03 | `chess_sim/charuco_face.py:37` | printed field centre offset | measured constant (2026-11-25 fit) | bypass | inference + calibration |
| FD-01 | `chess_sim/fiducials.py:39` | board.thickness_mm | hardcoded literal equal to the profile | bypass | rendering (mat-marker scenes only) |
| AL-01 | `chess_sim/aim_laser.py:125` | board width (8 squares + 2 borders) | committed profile | routed | rendering (aim laser) |
| MS-01 | `chess_sim/marker_scan.py:84` | board.layout_offset_mm | committed profile | routed | inference (scan planning) |
| MS-02 | `chess_sim/marker_scan.py:390` | board.layout_offset_mm | committed profile | routed | inference (scan planning) |
| TR-01 | `chess_sim/tool_reference.py:108` | capture.bench_calibration.intrinsics_px | committed profile | routed | rendering (reference mount) + inference |
| TR-02 | `chess_sim/tool_reference.py:120` | capture.width / height | committed profile | routed | rendering |
| TR-03 | `chess_sim/tool_reference.py:173` | capture.bench_calibration.intrinsics_px | committed profile | routed | inference |
| VG-01 | `chess_sim/vision_geometry.py:33` | compiled camera fovy | the compiled model | routed | inference |
| EN-01 | `chess_sim/env.py:359` | overhead camera fovy | AppearanceConfig (24 deg published) | bypass | rendering |
| AP-01 | `live/app.py:2792` | assumed_focal_px | live_config.json (690.0) or literal | bypass | display only |
| AP-02 | `live/app.py:1944` | motion.max_step_mm | committed profile | routed | live motion |
| AP-03 | `live/app.py:121` | board.board_half_mm | committed profile | routed | live motion + display |
| AP-04 | `live/app.py:122` | board.square_m | committed profile | routed | live motion + display |
| AP-05 | `live/app.py:125` | board.layout_offset_mm | committed profile | routed | inference |
| KM-01 | `live/kinematics.py:33` | board.square_mm | committed profile | routed | live motion |
| AM-01 | `live/aim.py:61` | board.board_half_mm | committed profile | routed | display |
| WR-01 | `live/wrist_scan_runner.py:89` | board.square_m | committed profile | routed | inference (scan) |
| WR-02 | `live/wrist_scan_runner.py:110` | board.square_m | committed profile | routed | inference (scan) |
| HX-01 | `tools/stage3_1dof_height_common.py:80` | render fovy for the Stage 3 receipt | hardcoded literal | bypass | historical experiment (receipt) |
| HX-02 | `tools/stage4_grid_metrology_common.py:44` | render focal for the Stage 4 receipt | hardcoded literal | bypass | historical experiment (receipt) |
| HX-03 | `tools/sim_keypoint_corpus.py:30` | render fovy for a saved corpus | hardcoded literal | bypass | historical experiment (dataset) |
| SS-01 | `live/board.json:5` | board pose (x, y, z, yaw) | gitignored session file | session | live motion + inference |
| SS-02 | `live/wrist_calibration.json:2` | wrist-roll zero / window | gitignored session file | session | live motion |
| SS-03 | `live/camera_yaw.json:3` | camera yaw offset | gitignored session file | session | inference |
| SS-04 | `live/live_config.json:20` | home pose | committed live config (not the static profile) | session | live motion |
| SS-05 | `live/app.py:212` | recovery pose | live/app.py DEFAULTS | session | live motion |
| SS-06 | `live/aim.json:5` | aim target for the overlay | gitignored session file | session | display |
| SS-07 | `live/tip_center.json:2` | tip centre pixel | gitignored session file | session | display |
| SS-08 | `live/live_config.json:15` | overlay focal | committed live config (690.0) | session | display |

### Why each bypass stays a bypass

| id | value | distance from profile | why it is not routed |
|---|---|---|---|
| F-01 | `scene.WRIST_CAMERA_MEASURED` (4c mount) | 93.21 mm from `capture.camera_in_tool` | It is the older 4c *scene* mount pinned to reproduce the 4c comparison branch; routing it to `camera_in_tool` would change every 4c render. #29 must reconcile the two 4c numbers. |
| F-02 | stock jaw gap `GAP_AT_ZERO = 0.0158` | n/a (stock tool calibration) | Only used when the stock tool is selected; the profile describes the installed CAD tool. Needs a `tool.stock` block in a later revision. |
| F-03 | `tip_frame.STOCK_TIP_M = 0.104425` | 0.000 mm | Already equal to `tool.tool_frame_table.stock_tip_m`; kept as tip_frame's own documented stock constant and cross-checked by `tools/audit_tip_frame.py`. |
| F-04 | `BoardConfig.jaw_tip_mm = 83.0` | 27.45 mm from `tip_in_chain_m` | Different quantity: a lift from the final frame in the *sim* convention, not the tip origin. Routing it would move every sim grasp target. For #29. |
| F-05 | `charuco_face.FIELD_OFFSET_MM = (0.18, -5.1)` | not in profile | A measured texture-mapping offset applied by the consumer (`handeye_bundle` UV path), not a rig dimension. Candidate for profile v2. |
| F-06 | `fiducials.DEFAULT_BOARD_THICKNESS` | 0.000 mm | Equal today; only used for mat-mounted marker scenes, which the ChArUco board does not use. |
| F-07 | overhead camera 24 deg | appearance value | A published-rig *appearance* setting; it does not measure depth. Out of scope. |
| F-08 | `assumed_focal_px = 690.0` | **138.0 px** from the 552.0 px render focal | Display-only overlay scale. Routing it would move overlay pixels; this is exactly the kind of silent second optic #25 exists to find. **Highest-priority #29 item.** |
| F-09/F-10/F-11 | Stage 3 / Stage 4 / corpus render fovy 47.0 | 0.000 deg | Pinned to the receipt or dataset they produced. Re-pointing them would make old receipts look regenerated. They are historical experiments, not live consumers. |

### The frame question (found, not assumed)

The brief states the chain tool frame and the sim's gripper-site frame are
"71.24 mm apart". **That is not what this tree measures.** The compiled
`gripperframe` site sits at `(0.000, 0.000, -0.11045) m` in `so101:gripper`
(`tests/test_frame_chain_contract.py::test_site_is_the_declared_tip_in_the_chain_body_frame`,
gap `0.000 mm`), i.e. the site **is** the declared tip. The real separations are:

| pair | distance | where it is declared |
|---|---|---|
| chain body origin → tip / `gripperframe` | **110.45 mm** | `tool.tip_in_chain_m` |
| 4c calibrated lens → reference scene mount | **93.21 mm** | measured in the contract test (F-01) |
| CAD lens connector → calibrated lens | 65.0 mm | `chess_sim/self_occlusion.py` lens anchor |
| camera housing proxy → lens | ~71 mm | comment in `chess_sim/scene.py:541` — the origin of the 71.24 figure |

So the only translation a consumer must apply is the **110.45 mm chain→tip**
(one sign convention: tip frame `+z` back up the fingers, approach `-z`), and the
site↔tool difference in the *live* model is a pure 90° roll declared as
`SITE_IN_TIP` in `live/mink_arm.py`, not a translation. Both are now asserted,
with the numbers above, by the frame-chain contract; nothing is left as an
unnamed offset.

---

## 2. Routing changes

One new module, `chess_sim/rig.py` (stdlib only — json/hashlib/pathlib/os), is
the consumer accessor over the committed profile; `live/rig_profile.py` remains
the enforcer. ``tests/test_rig_profile_contract.py`` asserts the two facades
resolve identical values for every static key, so there is one rig with two
roles, not two rigs.

| file | change |
|---|---|
| `chess_sim/rig.py` | **new.** `load/stamp/report_header`, typed getters for every static entry, `session()` delegating to the live resolver, `snapshot()`, and the declared-experiment gate (`RIG_EXPERIMENT_LABEL`). |
| `chess_sim/scene.py` | camera source, reference fovy, comparison fovy, measured-lens fovy → `rig`. |
| `chess_sim/gripper.py` | tool kind and asset pack → `rig` (stock fallback still resolves, now labelled). |
| `chess_sim/config.py` | `BoardConfig` square/border/thickness → `rig`. |
| `chess_sim/board_target.py` | `SQUARE_MM` → `rig.square_mm()`. |
| `chess_sim/charuco_face.py` | marker ratio and both default arguments → `rig.square_mm()`. |
| `chess_sim/aim_laser.py` | board width recomputed from `rig`. |
| `chess_sim/tool_reference.py` | bench intrinsics, aspect, `fovy_deg()` → `rig`. |
| `chess_sim/marker_scan.py` | `layout_offset_mm` defaults → `rig`. |
| `live/app.py` | board defaults and `/move` step cap → `rig`; the 690 px overlay focal left in place with a named comment. |
| `live/kinematics.py`, `live/aim.py`, `live/wrist_scan_runner.py` | board square / half extent → `rig`. |
| `live/rig_profile.py` | `_max_step_mm` now recognises the routed default (`_rig.motion("max_step_mm")`) and still catches a reintroduced literal. |
| `rig_profile/static.json` + manifest | two declared derived fovys added; regenerated with the project's own builder. |
| `tools/rig_profile_build.py` | declares those two fovys so `--write` reproduces the profile. |

Diff summary: the commit is `41 files changed, 3502 insertions(+), 47 deletions(-)`
— of the tracked files, `16 changed, +92/-47`; the rest is new. New files
`chess_sim/rig.py`, six `tests/test_*_contract.py`, `tests/_rigprobe.py`,
`tools/rig_consumer_map.py`, `tools/task25_regressions.py`,
`tools/task25_config_map.py`, `tools/rig_viewset.py`.

Environment overrides are now legal only as a declared experiment: a report
header refuses (`RigExperimentViolation`) when `ROBOT_WRIST_CAMERA`/`_FOVY`/
`ROBOT_GRIPPER`/`_ASSETS` differ from the profile without `RIG_EXPERIMENT_LABEL`.
Every report that uses `rig.report_header()` carries the profile id, revision,
file sha and canonical sha.

---

## 3. The six contract tests

| test | file | verdict |
|---|---|---|
| rig-profile contract | `tests/test_rig_profile_contract.py` | **PASS** (10) — one fact, two facades; incompatible components rejected; undeclared override refused; missing/edited profile refused; no env reads behind the resolver; consumer map verified. |
| camera-mount contract | `tests/test_camera_mount_contract.py` | **PASS** (4) — body-fixed camera, invariant over three joint configurations, equals the declared reference mount to 1e-3 mm and 1e-6 per axis; 4c mount is 93.21 mm away. |
| projection contract | `tests/test_projection_contract.py` | **PASS** (3) — compiled fovy == declared fovy; declared focal == compiled focal; off-axis points at 0.10/0.20/0.34 m agree with the canonical `projection.py` path. |
| board-face contract | `tests/test_board_face_contract.py` | **PASS** (6) — ids 5…36 on the 32 light squares from an independent layout anchor, b1 first, a1 dark, TL/TR/BR/BL corner order. |
| frame-chain contract | `tests/test_frame_chain_contract.py` | **PASS** (4) — chain→tip→site compose to the compiled sites; site is the tip (0.000 mm); 90° site rotation; deep geometry numbers. |
| observation regression | `tests/test_rig_observation_regression.py` | **SKIP**, named reason — see below. |

The observation regression is an explicit skip, not a fake: there is no held-out
physical set. The four capture sets (`live/captures_boardreg_20261127`,
`handeye_*`) record joints and marker **ids** only — no marker corner pixels —
and each contributed to a fit (4c mount, 35.6995° comparison scale, board pose).
The test body is implemented and documented; it activates the moment
`reports/task25_heldout_manifest.json` (`robot-arm-heldout-observations/1`,
`fit_used: false`, ≥5 entries with corner pixels) exists.

**New tests: 29 collected → 28 passed, 1 skipped.**

## 4. Proof by deliberate regression

`python tools/task25_regressions.py` — **5/5 injections fail as intended.**
Full transcript: `reports/task25_regressions_output.txt`.

```
R1 rendered mount swapped to 4c: INTENDED FAILURE
AssertionError: compiled 4c mount is 93.21 mm from the declared reference mount
  (x 67.656/0.415  y -2.916/60.343  z -10.885/-23.740)

R2 47 deg restored against measured optics: INTENDED FAILURE
AssertionError: worst off-axis projection error 98.37 px
  (47 deg f=551.96 px vs compiled f=833.01 px)

R3 printed face rotated 180 deg: INTENDED FAILURE
AssertionError: marker 5: face says (6, 7), layout says (1, 0)

R4 chain/site transform dropped: INTENDED FAILURE
  (site z 0.0 vs declared tip -0.11045: 110.45 mm error)

R5 incompatible camera mode: INTENDED FAILURE
ValueError: ROBOT_WRIST_CAMERA must be one of ('reference', '4c'), got '4X'
```

Each case runs the *contract's own* assertion against a deliberately broken rig,
so the failure shown is the test's real failure output, not a mock.

## 5. No-revert gate (Brian's ask)

Pose: gripperframe site driven so the jaw tip sits on **e4 at 60 mm** above the
playing surface. Joints solved once and reused for both passes
(`reports/task25_pose.json`), so "before" and "after" are the same pose to 1e-12
rad, not two IK solves that happen to agree.

| | value |
|---|---|
| tip position | `59.60 mm` above board top; `0.026 mm` / `0.344 mm` from the e4 centre |
| joints (rad) | `-0.075608115825, -0.471007047071, 0.140717572898, 1.671849459110, 0.0` |

| view | changed pixels | max abs diff | sum abs diff |
|---|---|---|---|
| wrist | **0** | 0 | 0 |
| external | **0** | 0 | 0 |
| orbit | **0** | 0 | 0 |

Requirement was zero; measured zero, at 640×480, comparing the full image area.
The renderer was first shown to be deterministic (two identical passes produce
identical sha256), so a zero here is meaningful rather than luck.

## 6. Test counts

- New contract tests: **29 collected, 28 passed, 1 named skip**.
- Full suite, hermetic (`robot-arm-sim test`, stock tool): **428 passed, 45 skipped, 1 failed** (474).
- Full suite, committed rig environment: **446 passed, 25 skipped, 3 failed** (474).

Neither failure is caused by #25. Both populations were re-run in a worktree
built from HEAD `b869649`, with the same environment, and fail identically:

| test | stock env, HEAD | stock env, now | CAD env, HEAD | CAD env, now |
|---|---|---|---|---|
| `test_board_registration::test_registration_recovers_the_nominal_board` | fail | **fail** | pass | pass |
| `test_dual::test_legacy_fixture_both_arms_physically_lift_and_place` | n/a | n/a | fail | **fail** |
| `test_dual::test_black_corner_knight_profile_closure_regression` | n/a | n/a | fail | **fail** |
| `test_layout_search::test_custom_tool_reaches_a8_…` | n/a | n/a | fail | **fail** |

- The board-registration failure is `edge_score 0.39297 > 0.4`. The threshold is
  tuned for the CAD tool's silhouette: with the stock tool the arm occludes a
  little more board face and the score falls 0.007 below the gate.
- The three CAD-env failures are `chess_sim/assets.py:50 ValueError: printed
  pieces require ROBOT_PIECE_ASSETS with set.json` — an unset environment
  prerequisite in this checkout, not a code path #25 touched.

Fixing either is a threshold/asset-provisioning question (the kind #29 owns); I
left them alone rather than move a gate to make a number green.

## 7. Deploy recommendation

Deploy is safe and should be done as a normal maintenance step, because the
routing changes take effect at import: **no restart is needed for correctness
today**, but the running service still holds the pre-#25 code, so the new
single-source behaviour only exists after a restart. Recommendation:

1. Merge the branch (no push from here) and let CI run the suite.
2. In a quiet window, `systemctl restart robot-live` **once**, with the launcher
   (it exports the profile values). Do not hand-export the four variables.
3. Verify `/api/status`: the rig header must show
   `bc250-chess-5y-reference` rev 1, canonical `a6d30092…`, `ok: true`, and
   `experiment: null`.
4. No arm motion is required to verify; the startup gate and the status header
   are enough. Take one wrist frame only if you want a visual.
5. If the profile sha `a6d30092…` is unwelcome because of the `#32` receipts,
   apply the documented rollback (move the two fovy constants into
   `chess_sim/rig.py`) **before** the merge; otherwise the two receipts stay as
   superseded history.

The one thing worth doing before the next live session is **F-08** — the 690 px
overlay focal against a 552 px render focal. It is display-only, so it does not
put a piece in the wrong place, but it is exactly the "second optic nobody
declared" pattern that produced the 75 %-scale lattice.

## 8. Artifacts

| path | size |
|---|---|
| `reports/task25_consumer_map.json` | 24,678 B (52 consumers) |
| `reports/task25_rig_contract_20261130.md` | this file |
| `reports/task25_config_map.png` | 223,735 B, **1100×1870** |
| `reports/task25_view_before/{wrist,external,orbit}.png` | 74,429 / 173,414 / 188,001 B |
| `reports/task25_view_after/{wrist,external,orbit}.png` | 74,429 / 173,414 / 188,001 B |
| `reports/task25_pose.json` | 457 B |
| `reports/task25_regressions_output.txt` | full 5-case transcript |
| `tests/test_rig_profile_contract.py` … `test_rig_observation_regression.py` | 6 files |
| `tests/_rigprobe.py` | subprocess probes (pinned env) |
| `tools/rig_consumer_map.py`, `tools/task25_regressions.py`, `tools/task25_config_map.py`, `tools/rig_viewset.py` | new tools |

Committed locally on `main`, **not pushed**.
