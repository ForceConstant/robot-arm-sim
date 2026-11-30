# Task 32 — committed rig profile, resolved and enforced

**Date:** 2026-11-30 · **Host:** cachyos (BC-250, `7.3.4-1.2-bc250-test`) · **Base commit:** `13a3d1b`
**Scope:** code + tests + receipts only. No deploy, no service restart, no arm motion, no `/move` or `/scan`, no push.

## The bug this closes

`chess_sim/gripper.py` reads `ROBOT_GRIPPER` and falls back to `'stock'` when it is unset, and the
launcher defaulted `ROBOT_GRIPPER_ASSETS` to `.private/gripper-assets` (the older mount). Neither
raised anything. The stock tool renders fovy 36° (f = 738.6 px) while the metrology uses the
reference lens (fovy 47°, f = 551.96 px): a 25 % focal mismatch that returns a confident lattice at
the wrong scale, so heights read ~25 % low and the closed loop stops early. Measured three ways on
this box today, with an unchanged-code probe:

| context | tool | fovy | f (px) | mount gap (mm) | parked tip (mm) |
|---|---|---|---|---|---|
| `robot-live.service` env (cad_parallel + 5y) | cad_parallel | 47.0 | 551.9622 | 158.745 | 84.533 |
| old launcher (nothing set) | stock | 36.0 | 738.644 | 144.879 | 86.53 |
| cad_parallel + **older** pack (the trap) | cad_parallel | 47.0 | 551.9622 | 141.821 | 96.16 |

The middle row is the silent fallback; the bottom row is the silent *mount* fallback the launcher's
literal default produced. Both are now refused.

## The static / session split, as implemented

Everything lives in **`rig_profile/static.json`** (schema `robot-arm-rig-profile/1`, revision 1,
canonical sha256 `544d3f55da2d3febbe1d89c148c7543ba699add61080820c6d773e5063703b45`) with its
SHA-256 manifest **`rig_profile/static.manifest.json`** (file sha256
`dd872ea62232386e3836bc9459c6551df501d6d7816325d9dee1b83d436c51a4`). Every value carries the file it
is checked against; nothing is implied by an env-var default.

**static — committed, resolved every run, abort on mismatch (28 declared keys, 34 resolved rows):**

* capture: mode `wrist_reference_640x480`, `camera_source` `reference`, `fovy_deg` 47.0,
  `focal_px` 551.9622, 640×480, render distortion zero; bench calibration
  `.private/phase11d/calibration.json` (intrinsics 831.897/833.014/320/240, 5-term distortion,
  id `handeye-2026-11-18T11-block4c`) **and** `camera_in_tool` 4×4 — all pinned by sha256.
* tool: `gripper` `cad_parallel`, `asset_pack` `.private/gripper-assets-5y`, pack content sha256
  `d2a11f1d98fb9673…`, pack profile microversion `4dca0986…`, `tip_in_chain_m` 0.11045,
  `mount_gap_mm` 158.745, `parked_tip_mm` 84.533, `tool_tip.json` stamp (pack/ok/asset_root/sha),
  and the tool-frame table (`so101:gripper` → `gripperframe`, tcp `[0,0,-0.11045]`, tip_reach 0,
  mount position/rotation).
* board: 28 mm squares, 8×8, 244 mm face (254 mm previous face recorded), 10 mm border, 3.2 mm
  thickness, charuco layout, plan `chess_sim/assets/marker_scan_plan_charuco.json` and
  `hardware/current_layout.json` pinned by sha256, offset 152 mm, half 122 mm.
* motion: P=32 / I=0 / D=32 (read from `live/pi_bridge/app.py` by source scan), take-up 3.5°,
  settle 0.6 s, settle deadband 3.5°, tolerance 3.0 mm, max step 45.0 mm, speed 0.3,
  pose timeout 12 s, control 30 Hz.

**session — recorded in the header, never enforced:** board pose (`board_x/y/z/yaw`), wrist-roll
zero and window (`live/wrist_calibration.json`), camera yaw, `home_joints`, `recovery_joints`, and
per-run drift/focus/exposure/offsets. They are emitted in the header under `session.entries` with
`enforced: false` and are structurally excluded from mismatch counting (test-covered).

## Resolver and refusal

`live/rig_profile.py` resolves each declared static entry to `{key, expected, resolved, source,
static_ok}`. Sources name the real origin, e.g. `env:ROBOT_GRIPPER`, `live_config.json`,
`file:…/calibration.json`, `derived: 240/tan(fovy/2)`, `chess_sim/gripper.py silent default 'stock'
- not committed`. `static_ok` is `False` (mismatch), `True` (verified) or `None` (deferred to the
deep pass — labelled, never counted as a match).

Refusal, verbatim, with `ROBOT_GRIPPER` unset:

```
RIG PROFILE REFUSAL - the resolved static rig does not match rig_profile/static.json:
  tool.gripper
    expected 'cad_parallel'   (committed profile)
    resolved 'stock'   (source: chess_sim/gripper.py silent default 'stock' - not committed)
  tool.asset_pack
    expected '/home/brian/robot-arm-sim/.private/gripper-assets-5y'
    resolved '/home/brian/robot-arm-sim/chess_sim/assets/custom_gripper'   (stock assets)
  tool.pack_sha256
    expected 'd2a11f1d…'
    resolved None   (pack directory missing)
Refusing to run: …
```

So the two values it names for the central case are **expected `cad_parallel` / resolved `stock`**
(and, in parallel, the expected 5y pack path against whatever pack actually resolved). Exit code 3
from `tools/rig_check.py`; `RigProfileMismatch` from `rig_profile.enforce()`.

Enforcement points:

* `tools/rig_check.py` — the tools-side gate (`--deep` adds the MuJoCo mount-gap measurement,
  `--json` for receipts, `--mode warn|off`).
* `live/app.py` — resolves and prints one machine-readable `RIG_PROFILE {…}` header line at import
  (mode `warn`, so inspectors/tests can import the module) and **re-checks with `enforce` before
  `uvicorn.run`**, refusing to serve on drift. `RIG_GATE=off` disables both. The running process was
  **not** restarted; this path is covered by test, not by a live restart.
* `scripts/robot-arm-sim` (installed to `~/.local/bin`, previous copy kept as
  `robot-arm-sim.bak-task32-20261130T121758`) — takes `ROBOT_GRIPPER`, `ROBOT_GRIPPER_ASSETS` and
  `ROBOT_WRIST_CAMERA` from the profile via `tools/rig_env.py`, prints each one it sets or defers to
  an override, and gains a `rig` subcommand. `test` stays hermetic (its modules set their own env).

Header (machine-readable, in `reports/task32_rig_header_deep.json`): schema
`robot-arm-rig-header/1`, component, git head + dirty flag, profile name/revision/file sha/canonical
sha, `ok`, `mismatches`, `unverified`, all 34 rows with value + source, and the session class.

## Evidence

Numeric verification, not eyeballing (caption names the evidence commit `0b2ec5a`, base `13a3d1b`) (`tools/task32_verify_evidence.py`, `EVIDENCE OK`):

| image | size | bytes | text rows |
|---|---|---|---|
| `reports/task32_ckpt1_baseline.png` | 1100×982 | 142,440 | 39 |
| `reports/task32_ckpt2_resolver.png` | 1100×782 | 132,577 | 30 |
| `reports/task32_ckpt3_refusal.png` | 1100×716 | 94,726 | 27 |

`ckpt1 == ckpt2 row by row: 21 rows compared, 21 MATCH, 0 DIFF.` ckpt1 was produced by
`tools/task32_ckpt1_probe.py`, which imports **no** task-32 module — its numbers come from the
unchanged code paths under the service environment. ckpt2 shows those same numbers beside the
resolver output. Nothing was changed to make them agree, because no calibration value was touched.
ckpt3 shows the refusal (three named mismatches, exit 3) above an accepted `--deep` run
(`ok=True`, `mismatches=[]`, 34 rows, 0 unverified).

## Tests

* New: `tests/test_rig_profile.py` — **21 tests** (20 pass by default, 1 deep test skipped unless
  `RIG_DEEP=1`). With `RIG_DEEP=1` all pass (`2 passed` for `-k deep`, including
  mount gap 158.745 mm / parked tip 84.533 mm / model fovy 47.0° measured from the compiled model).
* Full `tests/`: **400 passed, 44 skipped, 1 failed**. The single failure is
  `tests/test_board_registration.py::test_registration_recovers_the_nominal_board`
  (`edge_score 0.39297 > 0.4` fails) — reproducible on its own, deterministic, introduced by
  `72e6003` (board face 254→244 mm), and it imports nothing touched here. Baseline at HEAD is
  380 passed / 43 skipped / 1 failed, i.e. this task adds 20 passing tests and no regression.
* `live/tests`: **identical with and without the `app.py` gate** — 52 passed, 25 failed, 14 errors
  both ways (that harness needs the pack on `PYTHONPATH` for two modules and has pre-existing
  recovery-test failures). A/B run recorded in this session; no diff attributable to task 32.

## Diff summary

```
 M live/app.py                +27        (gate at import + enforce in __main__)
 A rig_profile/static.json     263 lines (the committed static set)
 A rig_profile/static.manifest.json
 A live/rig_profile.py         607 lines (resolver / header / refusal / deep check)
 A tests/test_rig_profile.py   257 lines
 A tools/rig_check.py           74
 A tools/rig_env.py             57
 A tools/rig_profile_build.py  362  (--write/--check/--deep; tree hashes; deep geometry)
 A tools/task32_ckpt1_probe.py 135
 A tools/task32_rig_evidence.py 283
 A tools/task32_verify_evidence.py 98
 A scripts/robot-arm-sim        73  (profile-driven defaults + `rig` command)
```

## Deploy readiness

**Ready to deploy, with one caveat to accept explicitly.** The unit already sets
`ROBOT_GRIPPER=cad_parallel` and the 5y pack, so a restart should pass the gate; on a stock
environment it now refuses instead of rendering a 25 %-wrong lens. Before restarting, run
`~/.local/bin/robot-arm-sim rig --deep` (exit 0 observed) so the mount gap is measured rather than
deferred. Restart remains a separate, explicit approval and was not performed.

What is *not* enforced at live startup: `mount_gap_mm` and `parked_tip_mm`, because measuring them
costs a MuJoCo build. They are labelled `deferred` in the static pass and enforced by
`tools/rig_check.py --deep`; a pack whose geometry changed is still caught at startup by the pack
content hash, which is part of the same static set.

Nothing in this task required changing a calibration value to become static. One number differs
from the brief's rounding: focal is **551.9622 px**, not 552 (`240/tan(23.5°)`); the metrology's own
`FOCAL_PX` computes the same value, so the profile records 551.9622 and the equality check is exact.
