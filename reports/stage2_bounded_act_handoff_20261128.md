# Stage 2 — bounded-skill ACT handoff (2026-11-28)

**Status: stage 2 complete in the sim envelope; bounded ACT is NOT adopted.**
The bounded ACT skill matches the scripted capture baseline with the full 30-step
chunk (24/24) but collapses to 8/24 with a 5-action replan cadence, on the same
frozen held-out set. Scripted control remains the controller and the safety
fallback. No Stage 3 work, no physical arm/gripper motion, no gate weakening.

## 1. Environment and tree

- Host: `cachyos-x8664`, `PRETTY_NAME="CachyOS"`, kernel through SSH alias
  `cachyos` (`brian@192.168.1.171`). All simulation, inference and tests ran
  there; **zero** sim frames, IK solves or inference steps ran on the
  Unraid/Docker host (local work was reading, `git`, `py_compile`, writing).
  No boot wrapper/fallback was needed.
- Head at start and during evaluation: `53fcf08371ed9041831df8335cb286b290a0d509`
  (`53fcf08`, "stage1: reach 5/5 at 3mm gate via FK-driven bounded rel + sag
  comp"). `git pull --ff-only`: `Already up to date.` Branch `main`.
- Only the new Stage 2 files were added; the pre-existing modified
  `reports/p1_*.png` and the pre-existing untracked scratch/live files were
  left untouched. Nothing under `camera_in_tool`, calibration files,
  `live/board.json`, `live/wrist_calibration.json`, `rig_state/`, or `.private/`
  was edited. No containers/stacks were touched; no push.
- Runner env on every run: `ROBOT_GRIPPER=cad_parallel`,
  `ROBOT_GRIPPER_ASSETS=.private/gripper-assets-5y`, `ROBOT_PIECE_SET=printed`,
  `ROBOT_PIECE_ASSETS=.private/piece-assets-v9-brian-parallel-knight`,
  `PYTHONPATH=.`; launcher `~/.local/bin/robot-arm-sim python|test`.
- Pi bridge pre/post read-only checks (`tools/stage1_bridge_check.py`):
  `mode REMOTE`, `armed true`, `fault null`, `estop false`, gripper `50.29`
  before and after. **No bridge POST, no `/scan`, no `jaw` field, no physical
  motion.** Sim close/lift only, inside MuJoCo.
- Runtime: simulator venv `.venv` Python 3.11.18 has MuJoCo/cv2 but no torch;
  the Phase 11b training venv is Python 3.12 with torch but no MuJoCo. To run
  both in one process, `tools/stage2_torch_bootstrap.py` adds the BC-250's
  already-cached cp311 CPU torch stack to `sys.path` in-process: torch
  `2.15.0+cpu`, torchvision `0.29.2+cpu`, sympy 1.14, mpmath, einops, from
  uv cache dirs `BWM-HQ4KB2yyzQ3G`, `UqmpNdpincOhrtqA`, `40raeOO5A44OnOV-`,
  `XTfpZZC0yzUSZ77v`, `lMSVJ9CvqzCBjrAz`. Nothing was installed/downloaded or
  changed on the host. The pinned ACT source hash is still verified by
  `act_runtime.load_act`. This differs from the Phase 11b training-time torch
  build and is recorded as a runtime qualification limitation, not a quality
  claim. MuJoCo physics/EGL on CPU; no GPU compute claim.

## 2. Handoff definition (declared before evaluation)

- **Stage 1 / scripted owns:** approach to the square and the guarded scripted
  primitives (transit → approach → descend → close → lift → carry → place →
  release → retreat). The sim-side approach uses the calibrated grasp point
  (the same perceived source the qualified scripted expert uses); no new
  calibration/board/rig state was written.
- **ACT skill owns:** only the last-centimetre alignment. Observation:
  wrist-only 224×224 RGB, six observed joint radians, and the explicit goal
  `[src_x, src_y, 0, dst_x, dst_y, 0]` in board metres (the Phase 11b recorder
  contract; no FEN, piece pose or simulator truth enters the policy).
  Action: a 30-step absolute-joint chunk at 10 Hz, each target held for 3×
  30 Hz control periods.
- **Bounder:** `bounded_alignment()` re-bases the predicted chunk on the
  measured joints and clips each per-action joint step to
  `ALIGN_MAX_STEP_RAD = 0.02 rad`; the resulting tool displacement is measured
  by FK and clamped to `HANDOFF_RANGE_M = 0.10 m`. The corrected source point
  goes to the scripted controller's existing `observed_source_xy` hook. The
  learned component never commands the full trajectory.
- **Trigger:** scripted approach reaches within 0.10 m of the grasp point with
  jaws open and no controller abort (`handoff_trigger()`).
- **Admission gate:** finite shape (30,6); reused Phase 11
  `action_chunk_gate.verdict` (request id, 1.0 s deadline, finite values);
  actuator-limit check; first-action and within-chunk delta ≤ 0.15 rad;
  neighbor-contact and disturbance guards on every executed action. In sim the
  render is synchronous (`SIM_CAPTURE_VERIFIED=True`); on the Pi this gate
  would still return `hold_replan:unverified_capture_age` without a real
  capture timestamp — no physical safety claim is made here.
- **Fallback:** any abstention, unsafe command, guard abort, or out-of-window
  correction hands the case to the qualified scripted controller at the nominal
  source point. Measured coverage below (§5).

## 3. Frozen held-out set and provenance

- Phase 11b export manifest: `reports/phase11b_export.json` / local
  `.private/phase11b/export/manifest.json`, sha256
  `3d6962e22a8f1acdcadc43c5adfc3f0dd2993358b04e3f64bd7f4e19391edcdc`
  (the file on disk hashes to `3ac4333712965d19e57b00fb4803bb9c5898c0a4bbb59db0c8605f44efb8d920`;
  the manifest's embedded `dataset_sha256` is
  `189c42fcfb7683667d92d0284ff02c1ce9ff7b0017f063f59d07da699f78162a`).
- Phase 11b dataset: 18,144 samples; 756 episodes; split every 4th episode of
  each bucket (567 train / 189 test, episode-disjoint).
- Frozen capture-only subset: schema `stage2-frozen-capture/1`, seed
  `20261128`, 24 whole test episodes, 12 sparse / 12 crowded, chosen by
  `random.Random(seed)` from sorted `(bucket, episode)` keys of the capture
  buckets. Frozen manifest canonical SHA-256
  `b58f02a379d6c762767ac64650583d9e0901f92248acd2f889b5f80eb757fb4a`.
  Example cases: `bishop/black/capture/crowded/episode_0003` (564 frames),
  `pawn/white/capture/sparse/episode_0011` (552), etc. Full list is in the
  receipt's `frozen.cases`.
- Checkpoints (read-only, under `.private/phase11b/`, never copied to tracked
  paths): seed1 `52ae02c701087f75f62aff6eb16b4f54df86f1011947164f076b39365f42f952`,
  seed2 `43a393ee48d0105411dbcc9766b20d905afae1441e25a33c25d7643041680a30`,
  seed3 `7facfb5482255340b9fce8d7cef1419553a911b3248c729659a52703d8caec36`.
  Pinned ACT graph source SHA-256
  `8d622935319af7d03f1efd95d51e726af2921010f7e4f5ec3742f62280493111`
  (51,565,446 params). No retraining was done.
- Raw receipt: `.private/phase11b/stage2_handoff_full_20261128.json` (24 cases,
  3 seeds, both cadences, 1,268.5 s wall). Aggregated from three consistent
  chunk receipts (`stage2_chunk_{0,8,16}.json`, each built from the same
  24-case frozen manifest). Public summary:
  `reports/stage2_summary_20261128.json`, sha256
  `9d724f3f363a86a8d47c227c30a0f3b163181dfaef260d77f84cfd01f79844fa`.

## 4. Capture-family results — bounded ACT vs scripted baseline

All numbers are on the same 24 frozen episodes; each policy seed sees 8 cases
(round-robin by case index). The scripted baseline is run on every case with
the identical randomized scene seed and layout draw as the paired ACT case.
Errors are true simulated placement error in mm under the shared evaluator.

| Route / cadence | n | success | median error mm | fallback | abstentions | replans mean | commands | inference total s | inference max s | unsafe actions | neighbor contacts | in window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scripted baseline | 24 | **24/24 (100.0%)** | 0.549 | — | — | — | — | — | — | — | — | — |
| Bounded ACT, replan every 5 | 24 | 8/24 (33.3%) | 118.346 | 4/24 (16.7%) | 4 | 5.38 | 1875 | 7.168 | 0.3186 | 0 | 0 | 24/24 (100%) |
| Bounded ACT, full 30-step chunk | 24 | **24/24 (100.0%)** | 0.527 | 2/24 (8.3%) | 2 | 1.00 | 1980 | 1.286 | 0.084 | 0 | 0 | 24/24 (100%) |

By crowding (same 24 cases):

| Slice | baseline | ACT c5 | ACT c30 |
| --- | --- | --- | --- |
| sparse (12) | 12/12, med 0.784 mm | 3/12, med 118.346 mm | 12/12, med 0.660 mm |
| crowded (12) | 12/12, med 0.521 mm | 5/12, med 134.814 mm | 12/12, med 0.458 mm |

By seed (8 cases each):

| Seed | baseline | ACT c5 | ACT c30 |
| --- | --- | --- | --- |
| 1 | 8/8 | 3/8 (37.5%), med 139.099 mm | 8/8, med 0.527 mm |
| 2 | 8/8 | 2/8 (25.0%), med 118.346 mm | 8/8, med 0.354 mm |
| 3 | 8/8 | 3/8 (37.5%), med 133.115 mm | 8/8, med 0.633 mm |

Interpretation: at the full 30-action chunk the bounded skill is statistically
indistinguishable from scripted control on this 24-case capture set (24/24 vs
24/24, median 0.527 vs 0.549 mm), and it does **not beat** the baseline. At a
5-action replan cadence it loses 16/24 cases with huge placement residuals:
six fresh chunks compound the bounded correction away from the calibrated
grasp point. This is a measured cadence effect, not an assumed one. No gate was
tuned after seeing these numbers. These are capture-family numbers only; the
move family was not re-evaluated here (Phase 11b remains negative in 2/3 seeds).

## 5. Cadence, safety fallback and limits

- Cadence 5: 5.38 mean replans/case, 1875 executed actions,
  7.168 s total inference (max single chunk 0.3186 s). Cadence 30: exactly
  1 replan/case, 1980 actions, 1.286 s total inference (max 0.084 s). Both
  consume a 30-action budget; only the replan grouping differs. Inference is
  CPU FP32 on the BC-250; no Pi 4 timing, transport or watchdog claim.
- Fallback coverage: cadence 5 — 4/24 fallbacks (4 `policy_abstain`, 0 unsafe),
  all 4 recovered to a scripted success (fallback success 4/4). Cadence 30 —
  2/24 fallbacks (2 `policy_abstain`, 0 unsafe), both recovered (2/2). Zero
  unsafe actions (joint-limit violations, collateral disturbance, guard aborts)
  were recorded in either cadence across all 24×2 attempts; zero neighbor
  contacts in the final runs. Scripted control still works when the policy
  abstains — demonstrated, not assumed.
- The 16 c5 cases that finished without an explicit abstention still failed
  on placement; this is a policy-quality result, not a fallback failure. The
  guard stack (contact/disturbance, chunk boundary, limits) held throughout.
- Sim capture age is synchronous and therefore admissible in this envelope;
  the Pi bridge has no verified capture timestamp, so no physical admission
  claim is made (the Phase 11 `motion_verdict` would still return
  `hold_replan:unverified_capture_age`).

## 6. Regression and receipts

- New deterministic tests `tests/test_stage2_handoff.py` (11 tests: contract
  constants, cadence budget equivalence, trigger, fail-closed admission, unsafe
  actions, fallback reasons, bounded alignment, manifest hash) — no arm motion,
  no torch import:
  `~/.local/bin/robot-arm-sim test tests/test_stage2_handoff.py --tb=short`
  → **11 passed in 0.15s**.
- Full suite with the runner env:
  `~/.local/bin/robot-arm-sim test --junitxml=/tmp/stage2_full.xml`
  → **2 failed, 313 passed, 22 skipped in 169.37s**; junit
  `tests=337 failures=2 skipped=22 errors=0`. The two failures are exactly the
  pre-existing ones: `test_dual::test_legacy_fixture_both_arms_physically_lift_and_place`
  and `test_wrist_scan_runner::test_runner_registers_and_labels_a_sim_board`.
  No new failure, none silenced; no acceptance gate changed. Baseline at
  `53fcf08` was 326 collected / 302 passed / 22 skipped / 2 failed; the +11
  collected/passed are the new handoff tests.
- `git diff --check` clean on the BC-250 (no whitespace errors).

### Exact command tails (BC-250, all via SSH `cachyos`)

```bash
cd /home/brian/robot-arm-sim
git pull --ff-only                      # Already up to date.; HEAD 53fcf08
# chunked evaluation, one detached process per 8-case chunk:
.private/phase11b/stage2_chunks.sh       # wraps the command below for starts 0,8,16
~/.local/bin/robot-arm-sim python tools/stage2_act_handoff.py \
  --export-manifest .private/phase11b/export/manifest.json \
  --source .private/lerobot-pinned/modeling_act.py \
  --checkpoint-template .private/phase11b/run_seedSEED/checkpoint.pt \
  --seeds 1 2 3 --cases 8 --select-cases 24 --start 0 --sparse 12 --threads 8 \
  --out .private/phase11b/stage2_chunk_0.json
~/.local/bin/robot-arm-sim python tools/stage2_aggregate.py \
  --chunks .private/phase11b/stage2_chunk_0.json \
           .private/phase11b/stage2_chunk_8.json \
           .private/phase11b/stage2_chunk_16.json \
  --out .private/phase11b/stage2_handoff_full_20261128.json
~/.local/bin/robot-arm-sim python tools/stage2_summarize.py \
  .private/phase11b/stage2_handoff_full_20261128.json \
  --out reports/stage2_summary_20261128.json
~/.local/bin/robot-arm-sim test tests/test_stage2_handoff.py --tb=short
~/.local/bin/robot-arm-sim test --junitxml=/tmp/stage2_full.xml
```

## 7. Physical gate — reported, not executed

Qualifying this handoff physically requires all three:
1. A human places a chess piece on the board (today the board has **no piece**;
   confirmed 2026-11-28 by rendered-frame detection and isolated visual
   review). Stage 1 intentionally aims at the nominal square centre and uses
   no piece detection, so it cannot supply this by itself.
2. **Explicit Brian authorisation for physical gripper close/lift.** This brief
   does not grant it; the standing rule makes gripper actuation a specific ask.
   No workaround, arm-motion substitute or `/scan` was used.
3. Pi bridge `http://192.168.1.167:8100/state` reachable, `REMOTE`, armed,
   no fault (it was, checked read-only).

Protocol prepared but **not run**: home first and verify ≤50 mm tip offset;
verify `tools/rig_state.py verify`; place piece; use the scripted perception
hook and the same bounded ACT correction with a **verified capture timestamp**
(the Pi must supply sequence ID/age or the action gate must abstain); guarded
close/lift with every leg printed, dry-run and clearance-checked, branch held,
stop on 409/fault/branch change; verify gripper value unchanged before/after;
leave homed. No physical capture-family score is claimed.

## 8. What remains / decisions

- Not adopted: bounded ACT does not beat scripted control on the capture
  family at either cadence (equal at c30, much worse at c5), and the move
  family remains negative in 2/3 seeds (Phase 11b). Scripted control stays.
- Stage 3 (general hand-eye) not started; exit criterion for stage 2→3 (a
  measured general hand-eye residual plus ACT beating scripted on both families)
  is not met. No general controller claim.
- Runtime limitation: the torch build used for inference differs from the
  Phase 11b training build; the pinned graph hash and checkpoint hashes are
  recorded, but this is a sim-envelope handoff receipt, not a deployment
  qualification.
- One earlier full-run attempt died silently after case 9 (no OOM evidence);
  chunking into 8-case processes with incremental receipts avoided the issue.
  One earlier chunk used a different frozen-set size; it was discarded and
  re-run so all three final chunks share the same frozen manifest. Both are
  recorded here rather than hidden.

## 7. Physical bounded handoff (2026-11-28) — CORRECTION to §7 above

**Correction (Brian, 2026-11-28 15:51, repeated in the physical brief): physical
gripper close/lift on the real arm is authorised for this task and no physical
chess piece is needed.** §7's "physical gate — reported, not executed" is
therefore superseded: the physical handoff mechanics were executed with empty
jaws at the fixed pose. The learned ACT policy was **not** used on hardware —
scripted FK-driven bounded alignment (the Stage 1 primitive) drove every
physical leg. Nothing in §§1–6 or any acceptance gate was changed by this work.

### 7.1 Two measurement paths, both with the full safety stack

| Run | Measurement | Result | Why it matters |
| --- | --- | --- | --- |
| `tools/stage2_physical_handoff.py` | gate-passing marker PnP (≥3 ids, ≤6 px RMS) | e5 converged to 0.91 mm true FK at iteration 3; lost the final frame at the board edge; a second run's d5 initial sense never recovered | PnP path is intermittently unavailable at the target square on this rig |
| `tools/stage2_physical_handoff_fkonly.py` (final receipt `reports/stage2_physical_handoff_fkonly_20261128.json`) | console `/keep-in` true FK | **3/3 complete handoffs, 3/3 alignment gates, 0 409s, 0 branch changes** | The correction signal in Stage 1's qualified `fk2` run was already true-FK residual; PnP was a measurement gate, not the control signal |

The wrist camera went dark after the second PnP attempt (frame mean 10.7,
87.7% pixels <5, 0–1 markers). Session-only exposure/gain 140–3005 µs ×
48–96 and a restore to the saved 2026-11-21 manual profile (700 µs, gain 64;
then aperture priority) did not restore detection. No calibration, rig state
or saved camera profile was edited; `tools/rig_state.py verify` still matches
the manifest. The FK-only path is declared as a **degraded measurement path**,
not a claim that PnP perception qualified physically.

### 7.2 Final FK-only handoffs — measured numbers

Runner env on every run: `ROBOT_GRIPPER=cad_parallel`,
`ROBOT_GRIPPER_ASSETS=.private/gripper-assets-5y`, `ROBOT_PIECE_SET=printed`,
`ROBOT_PIECE_ASSETS=.private/piece-assets-v9-brian-parallel-knight`,
`PYTHONPATH=.`; launcher `~/.local/bin/robot-arm-sim python`.

Declared before the final run: 3 empty-jaw handoffs e5, d5, e5 at the fixed
home approach pose; scripted true-FK-driven bounded `rel` alignment (gain 1.0,
12 mm lateral cap, +2 mm sag nudge every second leg, 3.0 mm true-FK gate,
32 mm z-drift stop); admitted cases get empty-jaw close 49.90 → 19.29 in
≤10-value steps, a guarded lift primitive, release to 70.29, retreat; every leg
printed, dry-run and clearance-checked; stop on 409/fault/branch change >5°;
home first and last; no piece, no `/scan`, no ACT on hardware.

| attempt | square | FK error before → after (mm) | iterations | z drift (mm) | close target → achieved | lift start z → achieved z (mm) | jaw before → after | abort |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |
| 1 | e5 | 38.00 → **0.14** | 3 | −11.1 | 19.29 → 19.69 | 121.2 → 96.8 | 49.90 → 70.08 | none |
| 2 | d5 | 49.35 → **1.98** | 4 | −12.1 | 19.29 → 19.69 | 121.6 → 101.9 | 70.08 → 69.89 | none |
| 3 | e5 | 37.60 → **1.12** | 3 | −11.4 | 19.29 → 19.69 | 120.8 → 96.7 | 69.89 → 69.89 | none |

Per-iteration true-FK errors: e5 #1 38.00 → 25.18 → 12.43 → 0.14;
d5 49.35 → 36.77 → 24.18 → 11.76 → 1.98;
e5 #2 37.60 → 24.88 → 12.05 → 1.12. All three met the pre-declared 3.0 mm
gate before any close.

Jaw legs (all printed and dry-run first): e5 #1 close value targets
42.25 → 34.59 → 26.94 → 19.29, achieved 42.64 → 35.28 → 27.15 → 19.69;
release targets 28.12 → 41.98 → 55.89 → 65.34 → 69.36 → 70.29, achieved
27.82 → 41.49 → 55.45 → 64.72 → 68.93 → 69.89. d5 and e5 #2 used the same
release ladder; their close ladders were 61.61 → 53.15 → 44.69 → 36.22 →
27.76 → 19.29 (achieved 62.14 → 53.44 → 45.03 → 36.52 → 27.92 → 19.69) and
61.46 → 53.02 → 44.59 → 36.16 → 27.72 → 19.29 (achieved 61.85 → 53.25 →
45.22 → 36.52 → 27.92 → 19.69). **Empty jaws closed and reopened; no piece
was on the board and none was lifted.** Jaw values changed only where commanded.

**Lift honesty:** the commanded three `rel dz +5 mm` legs each produce only
~0.7–1.8 mm of rise and drift the tip laterally, so after those legs the jaw
was ~9.8–14.5 mm BELOW its pre-lift height — a droop, not a lift. A guarded
joint-space `shoulder_lift -17°` then `-20°` fallback also dropped the jaw on
its first leg before raising it; final heights 96.8 / 101.9 / 96.7 mm are
recorded, not presented as a successful lift. Absolute `xyz` lift was tried
once and refused at 409 (12.049° approach error) at dry-run; that leg was
never sent. **The empty-jaw close/release primitive is qualified at the fixed
pose; the vertical lift primitive is NOT qualified on this rig.** This is a
new, measured finding, not a gate weakening.

### 7.3 Safety, provenance and state

- Final run: **62 printed legs**, every arm leg had `dry_run=True` first plus
  the `_path_clearance` sim check; every jaw leg had a dry-run and branch check.
  Zero `clearance False`, zero 409, zero branch changes (>5° wrist roll from
  0.09°), zero faults. Bridge before/after: `REMOTE`, armed, fault null,
  estop false. Home tip lateral 29.6 mm (<50 mm gate) before and after.
- Arm was homed first and last. After a later lift experiment the arm was
  re-homed and the jaw restored toward the original safe open value; final
  bridge read jaw 50.57, roll 0.09°, tip 29.2 mm lateral. Camera saved profile
  unchanged; `rig_state.py verify` still matches the manifest; `git diff
  --check` clean.
- An earlier PnP-path run crashed in Python just before its first close (a
  `self.jaw` name collision after a 0.91 mm alignment) — no jaw or arm leg was
  sent. A separate FK-only run stopped on a 409 at an absolute-xyz lift
  dry-run and was re-homed; its attempted close/reopen left the jaw at 19.69
  until manually restored. These attempts are disclosed here rather than
  hidden; none contributed numbers to the table above.
- Added tools: `tools/stage2_physical_handoff.py` (PnP path),
  `tools/stage2_physical_handoff_fkonly.py` (final FK-only path), both local
  and committed with this receipt on the BC-250. Reusable scratch dry-run
  receipts remain untracked and were not staged.
- Exact final command tail (BC-250, `cachyos`):

```bash
cd /home/brian/robot-arm-sim
git pull --ff-only                       # Already up to date.; HEAD d1160a6
export ROBOT_GRIPPER=cad_parallel ROBOT_GRIPPER_ASSETS=.private/gripper-assets-5y
export ROBOT_PIECE_SET=printed ROBOT_PIECE_ASSETS=.private/piece-assets-v9-brian-parallel-knight
export PYTHONPATH=.
~/.local/bin/robot-arm-sim python tools/rig_state.py verify
~/.local/bin/robot-arm-sim python tools/stage1_bridge_check.py
~/.local/bin/robot-arm-sim python tools/stage2_physical_handoff_fkonly.py \
  --targets e5,d5,e5 --gate-mm 3.0 --max-iterations 8 --gain 1.0 \
  --max-step-mm 12.0 --sag-comp-mm 2.0 --dz-every-legs 2 --z-drift-mm 32.0 \
  --jaw-close 19.29 --jaw-open 70.29 --lift-mm 15 \
  --declare "<pre-run declaration quoted in §7.2>" \
  --out reports/stage2_physical_handoff_fkonly_20261128.json
```

### 7.4 What changed vs the sim-only conclusion

- The physical handoff mechanics and the empty-jaw close/release primitive are
  now exercised on hardware with full numbers (3/3 alignment, 3/3 close, 3/3
  reopen); the sim-only §7 blocker is resolved. The PnP measurement path is
  not reliable at the target square, so the qualification used the true-FK
  measurement path with the caveat recorded above.
- The learned policy was **not** used on hardware: §4's conclusion (scripted
  control retained, ACT not adopted) is unchanged. No claim that ACT beats
  scripted on hardware is made.
- New physical finding: the `rel dz` lift primitive droops on this rig and
  absolute `xyz` lift is refused at the working pitch; lift needs a separate,
  scoped fix before any piece pick is claimed. No Stage 3 work was started.
