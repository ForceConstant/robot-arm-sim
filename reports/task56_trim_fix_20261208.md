# Task 56 follow-up — trim short-circuit fix and re-test

**Date:** 2026-12-08 · **Rig:** BC-250 `cachyos`, real SO-101, Pi bridge
`192.168.1.167:8100` armed, console `127.0.0.1:8080` (`robot-live.service`,
systemd user unit)
**Target:** e4 (`14, -14` mm), square empty · **Floor:** 38 mm tip / path
**Base commit:** `b7cb911`; this report, its JSON and the code are the follow-up
commit (not pushed)
**Raw data:** `reports/task56_trim_fix_20261208.json`

This is the reopened task #56. The #50 loop re-run found that the joint-space
trim stopped after one attempt on every lateral leg. The comparison that was
supposed to detect a joint-limit clamp actually detected the trim lead, so the
multi-attempt trim never ran.

---

## 1. Verdict

| # | Acceptance | Result |
|---|---|---|
| 1 | Trim test: a residual needing two trims is recovered, not `limit_blocked` | **PASS** — 3 new tests; `limit_blocked: false` on every push in the IRL runs |
| 2 | 8 lateral `rel` legs at 40 mm: tip z ±1 mm per leg, ±3 mm cumulative | **PASS** — per leg **−0.1…+0.7 mm**, cumulative **+0.6 mm** |
| 3 | #50 loop at e4, 40 mm, `min_tip_z_mm=38`, measured `J_move`, up to 8 iterations | **PASS** — converged in **2 corrections** (2.90 → 3.71 → 0.70 mm); min tip z **39.8 mm** |
| 4 | No path below 38 mm | **PASS** — every leg's clearance line ≥ 39.6 mm; `min_path_z` guard armed |
| 5 | No gripper, no live-config default change, no unrelated behaviour | **PASS** — gripper 73.52 throughout; `live_config.json` untouched |
| 6 | Service/board state | **PASS** — service restarted and active; board frame is the same-frame 6-marker solve (0.83 mm from the carried frame, no refresh needed) |

## 2. The bug, one line

`live/app.py` compared the clamped command against `target + residual`, but
`trim_target_deg` returns the command **including the 0.5° lift lead**. With any
nonzero lift residual the comparison always differed, so `limit_blocked` was
set and the loop broke after one attempt.

**Fix:** `trim_step()` returns `(command, residual, clamped)` and computes
`clamped` by comparing the returned command with the **lead-inclusive
unclamped** command. `trim_loop()` is the one pass the app now calls; the old
`target + residual` comparison is gone.

## 3. What the second trim exposed — two more measured fixes

The first re-test with only the comparison fixed ran four attempts per leg and
made things **worse** (cumulative −7.3 mm): the loop oscillated between two
stable heights ~3.7 mm apart. Two one-sided effects explain it, and both are in
the #56 measurements:

1. **The lead is only correct on the tip-rising branch.** On this shoulder,
   *decreasing* the lift angle raises the tip and that move is the one the
   servo swallows; *increasing* lift lowers the tip and gravity makes it exact.
   The old code added the lead in both directions, so a +0.4° fall with a +0.5°
   lead dropped the tip 3.7 mm. The lead is now added only when the lift
   residual is negative (tip-rising), and the app passes a zero lead when the
   tip must fall. (`trim_command_deg`.)
2. **Do not hunt across the deadband.** With the loop able to run, a repeated
   identical push could stall (no motion), and a reversal that overshot inside
   the per-leg gate walked straight back. The app now stops on a sign reversal
   inside `TRIM_STOP_MM = 1.0` mm, and after a no-motion push it escalates the
   lift lead 0.5 → 1.0 → 1.5° (cap 2.0°). (`live/app.py` loop.)

Development trace (same 8-leg protocol, each run on the live rig):

| run | z after (mm) | per leg (mm) | cumulative | max leg |
|---|---|---|---|---|
| comparison fix only, two-sided lead | 41.3, 38.4, 37.7, 34.9, 34.4, 35.0, 34.2, 34.5 | −0.5, −2.9, −0.7, −2.8, −0.5, +0.6, −0.8, +0.3 | **−7.3** | 2.9 |
| rise-only, wrong sign | 41.6, 40.8, 39.7, 39.4, 38.3, 38.2, 37.4, 36.7 | −0.5, −0.8, −1.1, −0.3, −1.1, −0.1, −0.8, −0.7 | **−5.4** | 1.1 |
| tip-rising only, no stop/escalation | 41.2, 40.3, 40.1, 39.6, 39.1, 39.5, 38.5, 38.4 | −0.5, −0.9, −0.2, −0.5, −0.5, +0.4, −1.0, −0.1 | **−3.3** | 1.0 |
| **final (this commit)** | **41.5, 42.1, 41.8, 41.9, 41.8, 42.0, 41.5, 42.2** | **−0.1, +0.6, −0.3, +0.1, −0.1, +0.2, −0.5, +0.7** | **+0.6** | **0.7** |

The passing run shows the intended behaviour: leg 1 took four attempts with one
lead escalation (0.916 → 0.723 → stalled → 41.476 mm); leg 8 stopped on a
`reversed_within_gate` overshoot (+2.757 → −0.706 mm) instead of walking back.
No push reported `limit_blocked`.

## 4. Unit tests

`tests/test_task56_rel_z_hold.py`: **16 passed**, including three new tests:

- `test_trim_step_with_lead_is_not_a_limit_block` — a led push on the
  tip-rising branch is not a clamp; the old `target + residual` compare would
  have called it one.
- `test_trim_step_reports_a_real_limit_clamp` — a real joint limit still
  reports `clamped=True`.
- `test_trim_loop_recovers_a_residual_that_needs_two_trims` — a 2° residual
  that the actuator only partly closes takes two legs, both unblocked, and ends
  inside tolerance.

The wider related suite (`test_task56_rel_z_hold`, `test_task50_sim_round3`,
`test_move_inference`, `test_servo_model`) is **60 passed**.

## 5. 8-leg re-test (the #56 gate)

Start z **41.6 mm** (the e4 descent's own 2 mm tolerance), 8 legs alternating
`+3 x` / `+3 y`. Settled tip z after each leg:

`41.5, 42.1, 41.8, 41.9, 41.8, 42.0, 41.5, 42.2 mm`

per leg `−0.1, +0.6, −0.3, +0.1, −0.1, +0.2, −0.5, +0.7 mm`;
**cumulative +0.6 mm**, **max leg 0.7 mm**. `pass_per_leg` and
`pass_cumulative` are both true. This is the gate that failed at 2.3 mm in the
#50 re-run.

Every leg was printed, dry-run, and checked with
`tools/phase2_path_clearance.py` (all `violations 0`, path min z ≥ 41.2 mm).
Gripper 73.52 throughout; homed at the end (tip 18.2, −10.4, 99.9 mm).

## 6. #50 loop re-test

Setup: home → `xyz` e4 z40 (`min_tip_z_mm=38`) → two recentre `rel` legs →
`+3 mm x` start → corrections, `J_move` full 2×2 from #50
(`[[-1.1725, -8.3300], [-3.7625, 0.1925]]` px/mm), step cap 6 mm, up to 8.

**Frame.** The frame check solved **6 markers** (ids 19, 22, 23, 27, 30, 35)
at the working pose: origin **(−5.34, −35.59, 443.63) mm**, yaw **−171.24°**,
normal `(0.0215, 0.0969, 0.9951)`, rms 1.43 px. The console carried
(−5.6, −35.0, 444.1) — a shift of **0.83 mm**, below the 5 mm refresh
threshold, so `POST /board` was not needed. `live/board.json` already holds the
good `(−5.24, −35.91, 443.12)` frame, not the bad carried solve from #50 §6.

**Error sequence** (same-frame board mm; px in brackets):

| state | board error mm |
|---|---|
| after goto | 14.63 |
| recentre 1 | 7.05 |
| recentre 2 | — (within 0.9 px) |
| start `+3 mm x` | **2.90** (16.52 px) |
| correction 1 | 3.71 |
| correction 2 | **0.70** (3.66 px) |

It converges in **2 corrections** (≤ 2 mm). The sequence is still
non-monotonic (2.90 → 3.71 → 0.70), the same aim-pixel/`J_move` noise #50
reported; it is not a clean contraction.

**z trace:** `41.3, 41.6, 41.5, 40.8, 39.8, 40.2 mm` (goto then the five
lateral legs). Per-leg `+0.3, −0.1, −0.7, −1.0, +0.4 mm`; **max 1.0**,
**min 39.8**. Every leg's clearance line ≥ 38.8 mm; the `min_path_z=38` guard
was armed and never refused. No 409, no floor trip. Gripper 73.52 throughout.
Homed at the end (tip 19.8, −30.5, 92.1 mm; lateral 36.4 mm and z within the
home tolerances, though lower than the usual 99–100 because the last home leg
stopped 1.28° inside the servo band).

## 7. Safety and state

- Pi bridge checked `armed`, `REMOTE`, no fault/estop before every leg; each
  leg printed, dry-run, and passed through `phase2_path_clearance` before
  streaming.
- **Gripper never actuated** (73.52° throughout); `live_config.json` untouched.
- **Service:** `robot-live.service` (user unit) restarted after the unit tests;
  active. The running process is the edited `live/app.py`.
- **Board:** the console frame after restart was (−5.6, −35.0, 444.1) and the
  6-marker same-frame solve agreed to 0.83 mm. No persistent frame change was
  made in this task (unlike the #50 run, which had to refresh a 20 mm-drifted
  carried solve).
- **Post-loop frame note:** after the loop's final home the console's
  *in-memory* planning frame drifted to a bad carried solve
  **(−0.3, −54.1, 453.0)** from the overlay authority at that pose, while
  `live/board.json` stayed the good 6-marker **(−5.24, −35.91, 443.12)**. The
  loop numbers above were taken on the good frame. A final service restart
  reloaded `board.json`; the live frame is now **(−5.7, −35.2, 444.0)** and the
  tip reads home at **(17.6, −10.2, 99.3)**. This is the same
  carried-vs-measured frame class #50 §6 documented, here appearing on the
  post-loop pose rather than before the run.
- Bounded: 8 legs in the 8-leg test, 8 motion commands in the loop (goto, two
  recentres, start, two corrections, two homes). Home in a `finally` block.

## 8. Caveats

**The actuator is still bistable and posture-dependent.** At this 40 mm
posture the two stable heights are ~3–4 mm apart, and a push that is inside
the band moves nothing. The final loop does not chase the last fraction of a
millimetre: it accepts a reversal that lands inside the per-leg ±1 mm gate
(`TRIM_STOP_MM`) and escalates only after a no-motion push. That is why
`z_hold.ok` can be `False` for a 0.6–1.0 mm miss while the per-leg gate still
passes. On the 8-leg run leg 5 sat ~0.9 mm below its own `want_z` after three
identical pushes and was accepted; its *leg delta* was small, so the gate
passed. A longer walk or a more extended posture could still drift.

**The loop is non-monotonic.** It meets ≤ 2 mm in two corrections but
overshoots first (3.71 mm). The #50 aim-pixel drift and the `J_move` measured
at ~70 mm are unchanged; this task fixed the trim, not the visual-servo
identification. A frozen aim pixel per loop, or a 40 mm `J_move`
re-identification, is still the clean next step if tighter convergence is
needed.

**Scope.** Only the 8-leg z gate and the #50 loop were re-run on the rig. The
tip-floor refusal path was not re-exercised end-to-end (it is unchanged and the
unit tests cover the named refusal), and no other `rel`/`xyz` behaviour was
touched.

## 9. Reproduce

```bash
cd /home/brian/robot-arm-sim
.venv/bin/python -m pytest tests/test_task56_rel_z_hold.py -q
.venv/bin/python tools/task56_irl_20261208.py --phase fixed
.venv/bin/python tools/task50_irl_20261208.py loop56 --iterations 8
```
