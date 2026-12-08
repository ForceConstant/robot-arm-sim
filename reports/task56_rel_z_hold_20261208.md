# Task 56 — lateral `rel` legs lose z: root cause, tip z-hold, tip floor

**Date:** 2026-12-08 · **Rig:** BC-250 `cachyos`, real SO-101, Pi bridge
`192.168.1.167:8100` armed, console `127.0.0.1:8080` (`robot-live.service`)
**Board:** task #56 (ticket 116) · **Target:** e4 (`14, -14` mm), square empty
**Measured console frame during the runs:** origin (−5.4, −34.9, 444.9) mm,
yaw −171.2° · **Ladder:** board 28 mm, tip 110.45 mm below the flange
**Raw data:** `reports/task56_rel_z_hold_20261208.json`
**Code:** `10534ef` (fix and tests), `03230c9`/`f435527` (cleanup) — the tree
`f435527` is what `robot-live.service` is running; this report and its JSON are
the follow-up commit

---

## 1. Verdict

| # | Acceptance | Result |
|---|---|---|
| 1 | 8 lateral `rel` legs at 40 mm: tip z ±1 mm per leg, ±3 mm cumulative | **PASS** — per leg −0.8…+0.8 mm, cumulative **+0.1 mm** (prior run: −0.5 mm, max 1.0) |
| 2 | `min_tip_z_mm` below the floor refused, named reason, no motion | **PASS** — 409 `reason: tip_floor`, `moved 0.000 deg` |
| 3 | Bounded loop with the #50 `J_move` holds z and converges | **not run** (see §8; the z-hold was the deliverable and it is the piece that loop was missing) |
| 4 | Tests for the z-hold maths, the guard and the settle helper | **PASS** — 13 new tests; 70 relevant tests green |
| 5 | No gripper, no config default change, no unrelated behaviour change | **PASS** — gripper 73.52 throughout, `live_config.json` untouched |

The bug reproduces exactly as reported. On the fixed code with the hold
switched off (`z_hold: false`) the same eight legs still lose **14.2 mm**; with
the hold on they lose **0.5 mm**.

## 2. Root cause — three terms, measured

The #50 report attributed the loss to "the allowed orientation error swings the
~100 mm-offset tip, and the servo lands ~2 mm below". Only the second half is
right, and the first is not the mechanism. Measured decomposition:

### (a) Flange-vs-tip transform — **0.0 mm**, not a cause

`rel` built the goal by translating the *flange* and solving without a tool
frame. With the orientation held, a flange translation **is** an exact tip
translation (the jaw frame is a fixed offset in the flange frame), so at the
recorded 40 mm posture the solve lands the tip at **0.00 mm** of z error
(offline reproduction, `kinematics.solve`, rig limits, 0.1 mm position error).
The defect is not the arithmetic: it is that the solve and the gate both graded
the **flange**, so any miss reached the arm as an unchecked tip miss.

### (b) Solver bound margin — **−1.6 mm at 90–100 mm**, 0 at 40 mm

`ArmKinematics.solve` plans inside `_bounds(1.6)`, i.e. 1.6° inside every joint
limit, and clips the seed into that box. At the measured 97 mm posture
`wrist_flex` is **98.07° against a 98.79° limit**, so the seed was clipped to
97.19 before the solve began and a pure lateral `+3 mm x` leg landed the tip
**1.6 mm low** (reproduced offline; 0.03 mm with the limit removed). This is
posture-dependent and explains the high-altitude losses, not the 40 mm walk.

### (c) Execution — **the dominant term at 40 mm**

The solved target has the right tip (0.1 mm), yet the arm lands below it. The
recorded joint readback shows why: on a `+3 mm y` leg `shoulder_lift` is
commanded from −5.23° to −6.55° and settles at **−5.58°**, i.e. **1.0° short**.
The servo has a **direction-dependent band**: with the same joint, measured
against tip height at 40 mm,

| commanded `rel dz` | achieved |
|---|---|
| −2.0, −8.0 | −2.0, −8.0 (exact) |
| +2.0 | +0.1 |
| +3.0 | +0.2 |
| +5.0 | +1.1 |
| +8.0 | +3.3 |

Falling is gravity-assisted and exact; **rising is swallowed** until the
command passes ~3.5 mm (≈1.9°) of band. A 3 mm lateral leg only needs ~1.3° of
lift, so it sits inside the band, the stream stops at its 3.5° settle allowance,
and the tip arrives ~2 mm low. Two legs in four need the lift to go up, which
is why the y legs lost 2.5–3.1 mm and the x legs 0.6–1.1 mm.

The trajectory of that 1°: with a 110.45 mm tip offset, 1° of lift is ~1.9 mm
of tip, and the same lift residual also **overshoots y by ~2 mm** (the trim
records below show `error_mm ≈ [0.1, −2.0, +2.8]` before every correction).

## 3. What was tried and rejected (all measured)

| mechanism | result |
|---|---|
| `take_up: true` on the lateral leg | applied 3.5°, and a `+3 y` leg lost **6.8 mm** — worse than plain |
| re-ask the absolute **tip** goal (z + measured error) | a 2.86 mm ask moved **0.52 mm**; and it bought height with lateral drift: y ran **+39 mm over 8 legs** |
| tip re-ask led on **every** joint by the deadband | z passed, but a +3 mm step became **+4.7 mm** (pan has no such band) |
| **joint-space trim** (shipped) | one trim per leg; a 2.87 mm z error recovered to 0.24 mm |

## 4. The fix (`live/app.py`, `live/kinematics.py`, `live/rel_hold.py`)

1. **Tip-space goal.** `rel` now builds the goal as `fk @ TIP_IN_CHAIN` with the
   position translated along the board axes, and solves with
   `tool_frame=TIP_IN_CHAIN`, so the reported and gated error is the **tip**
   error. Delta semantics and the 120 mm limit are unchanged.
2. **Seed is a legal solution.** `kinematics.solve` widens the planning box to
   include the joint value the arm is already holding (never beyond the
   physical limit). Removes the 1.6 mm high-posture loss without loosening any
   limit. (`live/kinematics.py`, 12 lines, tested at both postures.)
3. **Solve-side z hold.** `rel_hold.solve_z_hold` re-asks the solver with the
   shortfall added back; if the solved tip is still off by > 0.5 mm the leg is
   **refused** (`z hold: the solve missed …`) rather than streamed.
4. **Measured joint trim.** After the leg, a settled readback drives up to four
   bounded trims of the **solved joint target**: each commands it pushed past
   itself by the residual, plus `TRIM_LEAD_DEG = 0.5°` on `shoulder_lift` only
   (the gravity-loaded joint). The command is clamped inside the joint limits;
   a clamp stops the loop. The tip follows the solved target because the joint
   target already has the right FK tip.
5. **Tip floor.** `min_tip_z_mm` (per request, default `None`) is checked on
   the `rel` target, on the `xyz` target and solved tip, and on every achieved
   tip; a breach raises `FloorError` → HTTP 409
   `{"reason": "tip_floor", "report": {...}}`. It is **not** a global clamp: a
   grasp approach without the key behaves exactly as before.
6. **Settle helper.** `live/settle.py` — two consecutive reads must agree
   (<0.4° joints, <1.5 px markers) before a measurement is believed;
   `SettleTimeout` instead of a moving read. The trim uses it every time.

## 5. IRL result — 8 legs, alternating `+3 x` / `+3 y`

Start: `xyz` to e4 at 40 mm (landed 41.1–42.0 mm — the descent's own 2 mm
tolerance). Settled tip z after each leg, board frame fixed at
(−5.0, −34.9, 445.0) during the run:

| leg | command | control (`z_hold: false`) | fixed |
|---|---|---|---|
| 1 | `+3 x` | 40.0 | 41.5 |
| 2 | `+3 y` | 37.2 | 42.0 |
| 3 | `+3 x` | 36.5 | 41.4 |
| 4 | `+3 y` | 33.4 | 42.2 |
| 5 | `+3 x` | 32.6 | 41.5 |
| 6 | `+3 y` | 30.1 | 42.1 |
| 7 | `+3 x` | 29.5 | 41.3 |
| 8 | `+3 y` | 26.9 | 42.0 |
| **cumulative** | | **−14.2 mm** | **+0.1 mm** |
| **max per leg** | | 3.1 mm | 0.8 mm |

(An earlier run on the same code, start 42.0 mm, gave cumulative −0.5 mm and
max per leg 1.0 mm. Both are in the JSON: `phases.fixed` and
`prefix_control_old_code.repeat_fixed_40mm`.)

Per-leg deltas, fixed: −0.4, +0.5, −0.6, +0.8, −0.7, +0.6, −0.8, +0.7. The
alternating sign is the trim working; the pre-fix legs all fall one way.

Each fixed leg needed **exactly one trim**. Example (leg 2): measured
`[0.05, −2.25, +3.11]` mm from the target; pushed lift by −1.65°, roll by
−0.22°; final error ≈ 0.

**x/y semantics improved, not traded.** Every leg travelled closer to its
command than in the control: x +2.7 mm/leg (control +2.1), y +3.2 mm/leg
(control +4.5) for a +3 mm ask. Total drift over the run was 11.4 mm x and
12.9 mm y for 4 × 3 mm each way.

## 6. Tip floor — the refusal

```
POST /move {"mode":"xyz","x_mm":14,"y_mm":-14,"z_mm":25,
            "tolerance_mm":2,"min_tip_z_mm":38}
409 {"error":"tip floor: target tip z 25.00 mm is below min_tip_z_mm 38.00 mm",
     "reason":"tip_floor","report":{"requested_z_mm":25.0,
     "start_tip_z_mm":98.66,"min_tip_z_mm":38.0}}
```

Max joint movement between the settled before/after reads: **0.000°** — no
motion, no recovery needed. The refusal comes before the solve, so it also
pre-empts the reach gate that used to answer first ("no reachable pose: off by
3.4 mm").

## 7. Settle behaviour

`settle.agree`/`wait_settled` implement the #50 §7 rule as a helper: any pair of
reads closer than 0.4° (joints) and 1.5 px (markers) is a settled pair, and a
pair that never agrees raises `SettleTimeout` naming the disagreement. The
move path uses the joint term; the IRL driver settles before every tip read.
The confident-wrong 28 mm lock from #50 cannot be repeated through this path
because a moving read is never returned, only an exception.

## 8. What remains

* **A piece-aware floor.** `min_tip_z_mm` is caller-supplied. A grasp approach
  legitimately goes to ~23 mm, so there is no global floor and the caller has
  to pass one. That is the intended contract, but it is a per-call promise.
* **The #50 closed loop was not re-run.** Its z walk was the failure this task
  fixed; with the height held a bounded loop should now converge, but the loop
  also needs the aim/Jacobian corrections from #50 (the image geometry moves
  faster than the lateral correction at 40 mm). Running it is the natural next
  test, and it should pass `min_tip_z_mm: 38`.
* **The actuator band is posture-dependent.** The trim converges at 40 mm and
  at 27 mm (a run at 27 mm held +1.1 mm cumulative, one leg 1.2 mm — outside
  the per-leg ±1 band). Deeper than ~25 mm the arm is more extended and the
  band grows; a caller working there should expect a looser hold or pass a
  larger `z_hold_tol_mm`.
* **`board.json` snapshot drift** makes `tests/test_frame_pins.py` fail
  (`board.json canonical drifted`) and a MuJoCo EGL crash aborts
  `test_board_registration.py` / `test_hand_eye.py` in this container. Both
  pre-date this task and are untouched.

## 9. Reproduce

```bash
cd /home/brian/robot-arm-sim
.venv/bin/python -m pytest tests/test_task56_rel_z_hold.py -q
# before/after, 8 legs each, bounded to 16 legs:
.venv/bin/python tools/task56_irl_20261208.py --phase all
# single phases (each homes first and homes in a finally block):
.venv/bin/python tools/task56_irl_20261208.py --phase control   # z_hold false
.venv/bin/python tools/task56_irl_20261208.py --phase guard
.venv/bin/python tools/task56_irl_20261208.py --phase fixed
```

The actuator probes that produced §2(c) and §3 are
`tools/task56_probe_{z,up,droop,takeup}.py`; each homes, prints every leg,
runs `tools/phase2_path_clearance.py` and never touches the gripper.

## 10. Files

`live/rel_hold.py` (new), `live/settle.py` (new), `live/app.py`
(`_rel_locked`, xyz floor, `FloorError`, `_z_hold_trim`),
`live/kinematics.py` (seed bounds), `tests/test_task56_rel_z_hold.py` (new, 13 tests),
`tools/task56_irl_20261208.py` (new), probes,
`reports/task25_consumer_map.json` (regenerated: app.py lines moved).

No config file changed. `robot-live.service` was restarted onto the final code
and the 8-leg run above was taken on it.
