# Task #54 — sim hardware-error profile at the joint boundary

**Date:** 2026-12-08
**Host:** `cachyos` (BC-250), `/home/brian/robot-arm-sim`, base HEAD `04fab6d`
**Profiles:** `ideal` (default) · `measured-rig` · `population-p95`
**Scope:** simulation only. No hardware motion, no bridge command, no `/move`, no
gripper, no `live_config.json` change, no `robot-live.service` restart.
**This is not an IRL prediction.** See “What it does not prove”.

---

## 1. What was built

A new stdlib+numpy module, `chess_sim/servo_model.py`, with a stateful
`ServoModel.apply(command_deg) -> achieved_deg`. It is wired into the existing
review-film render seam (`tools/review_film.py::ReviewRenderer.pose` and
`frame_at_joints`) so the **achieved** joint vector is what MuJoCo's forward
kinematics and the camera see — not a noise term added to a reported number.

Boundary model, applied per joint in this order:

| step | model | provenance |
|---|---|---|
| 1. encoder quantisation | round to `360/4096 = 0.087890625 deg` | STS3215 4096 counts/rev; the “0.088 deg/count” in the reports |
| 2. deadband | commanded delta `|Δ| ≤ 0.87890625 deg` (10 counts) → no motion | robonine bench, n=1 servo at P=16 (~10 counts); #44 carries ~0.9 deg forward as the rig’s band; `live/play_model.json` records the rig as P=32, where the band is **unmeasured** |
| 3. direction-dependent lost motion | asymmetric play operator: moving + lands at `command + p⁺`, moving − at `command + p⁻`; if the landing is not past the current angle the play is not taken up and the joint does not move | `live/play_model.json` for the two measured joints; holdcheck median lost motion for the unmeasured ones |
| 4. settle scatter | Gaussian per joint, seeded by `(seed, move_index)`, drawn once per move and applied only to joints that moved | holdcheck median settle sd |
| 5. camera / extrinsics | **not modelled, separate and off** | instruction |

`ideal` short-circuits before any arithmetic or draw: it returns the command
array unchanged, so an attached ideal model is byte-identical to no model.

### Constants and provenance

`measured-rig`

| joint | play `p⁺ / p⁻` (deg) | source |
|---|---|---|
| shoulder_pan | −0.375 / +0.375 | **UNMEASURED on our rig** — holdcheck median lost motion 0.75 deg, symmetric band |
| shoulder_lift | **+0.71 / −0.16** | `live/play_model.json` measured landing offsets, 2026-12-01, P=32, take-up ON 3.5 deg |
| elbow_flex | **+1.715 / +0.22** | same |
| wrist_flex | −0.57 / +0.57 | **UNMEASURED** — holdcheck median lost motion 1.14 deg |
| wrist_roll | −0.365 / +0.365 | **UNMEASURED** — holdcheck median lost motion 0.73 deg |
| gripper | 0 / 0 | jaw, not a positioning joint, never in take-up |

Settle sd (all `measured-rig` / `population-p95`): shoulder_pan 0.20,
shoulder_lift 0.42, elbow_flex 0.42, wrist_flex 0.26, wrist_roll 0.13 deg
(holdcheck medians, `reports/task44_so101_repeatability_20261208.md`).

`population-p95`: holdcheck median lost motion for **all five** arm joints —
0.75 / 0.79 / 2.59 / 1.14 / 0.73 deg as symmetric bands
(`p⁺ = −L/2`, `p⁻ = +L/2`) — and the same settle sd. It is “a typical arm of
this model”, not our arm. (The name follows the task; the numbers are the
community medians, which is what the task supplied.)

No constant was fitted to a result. Every number is either read from
`live/play_model.json`, quoted from the two reports, or defined by the encoder.

---

## 2. Acceptance — measured results

Run: `MUJOCO_GL=egl .venv/bin/python tools/task54_servo_profile.py`
(board `e4`, tip 50 mm above the board top; board origin −11.5, −37.7 mm, yaw
−165.5 deg, from `live/board.json`; `irl_prediction: false`).

### (1) Ideal inertness — **PASS**

- `tools/play_model_sim_inertness.py`, with the new module present and the
  default path selecting `ideal`: **identical = true**, coverage 5/12,
  median 0.1 mm, max 0.29 mm, `stored_sha == now_sha == 0d1d9b088108ac7c`.
- In the same run, `ReviewRenderer.pose("e4", 50)` with no model and with an
  attached `ServoModel("ideal")`: **qpos identical = true, tip identical = true**.
- Tests enforce it: `test_ideal_returns_command_exactly`,
  `test_ideal_is_flagged_inert_and_draws_nothing`,
  `test_renderer_ideal_model_is_byte_identical`.

### (2) Measured profile reproduces the rig — **QUALIFIED PASS**

5 repeats, reset to home each time, command the same pose (task #36 protocol):

| metric | ideal | measured-rig | population-p95 |
|---|---|---|---|
| 3-D tip peak-to-peak | 0.000 mm | **7.224 mm** | 7.436 mm |
| lateral aim-error p-p (task #36 metric) | 0.000 mm | **4.327 mm** | 6.406 mm |
| lateral per-repeat errors | 0 | 1.39, 0.97, 1.58, 5.30, 1.21 mm | 2.55, 1.01, 3.70, 7.41, 2.03 mm |
| x / y / z ranges | 0 | 1.85 / 5.98 / 3.60 mm | 1.87 / 6.13 / 3.77 mm |

The **lateral** p-p (4.33 mm) sits inside task #36’s 3.8–6.1 mm band. The **3-D**
p-p (7.22 mm) is above it because it includes vertical motion and is the
max-pairwise distance, not a scalar aim error. A 5-sample p-p is a noisy
statistic: over 200 independent seed bases, measured-rig’s 5-repeat 3-D p-p has
**median 5.303 mm, 5–95 % [2.874, 8.995] mm** — the task #36 band is inside that
interval, and the single draw of 7.22 mm is a high-but-plausible sample. Reported
as a qualified pass, not as 7.22 = 6.1.

Stall (from a pose sitting exactly on target, command a lateral tip shift):

| commanded | measured-rig achieved | fraction |
|---|---|---|
| 1 mm | 0.072 mm | 7 % |
| 2 mm | 0.072 mm | 4 % |
| 3 mm | 1.849 mm | 62 % |
| 4 mm | 3.442 mm | 86 % |
| 5 mm | 3.897 mm | 78 % |

At the measured 10-count band, **1–2 mm stalls completely**; 3–4 mm are only
partially acted on because one joint’s share (shoulder_pan, 1.14 deg at 3 mm)
crosses the band before the others. So the task’s “2–4 mm stalls” is true at
2 mm and **partial at 3–4 mm** at this pose/direction. This is a measured result,
not a tuned one; the threshold is ~2.5 mm at this Jacobian.

### (3) Gate demo — **PASS**

A bounded aim/convergence loop, `measured-rig`, starting 2 mm off the target,
8 iterations, 5 repeats:

| strategy | final error, 5 repeats (mm) | median | p-p |
|---|---|---|---|
| `direct` | 2.096, 2.096, 2.096, 2.096, 2.096 | **2.096** | 0.000 |
| `constant-approach` (#44, one side, global 4 deg take-up) | 0.755, 0.714, 1.372, 3.546, 2.301 | **1.372** | 2.832 |
| `per-joint-take-up` (#44, per-joint play-sized) | 0.755, 0.776, 1.372, 3.799, 2.301 | **1.372** | 3.044 |

`direct` never moves: the 2 mm correction is inside the band on every joint, so
all 8 iterations and all 5 repeats report exactly 2.096 mm. Both #44 variants
break the stall and converge to the **settle floor** (median 1.37 mm). They do
not reach sub-mm because the seeded settle scatter remains; the demo shows the
stall and its recovery, not a production controller.

### (4) Receipts — **PASS**

Every result in the JSON names the profile (`ideal` / `measured-rig` /
`population-p95`), the board (`e4`, origin −11.5/−37.7 mm, yaw −165.5 deg), the
tip height (50 mm), the frame (board frame, `so101:gripperframe` site, sim scene
`reference`), and `irl_prediction: false`. No non-ideal result is presented as
an IRL prediction.

### (5) Tests — **PASS**

`tests/test_servo_model.py`: **15 passed**. Covers quantisation, deadband,
direction-dependent play (measured constants and a symmetric band), seeded
repeatability and seed dependence, hold-does-not-add-settle, zero/inert default,
population-vs-measured labelling, and the renderer seam (ideal identical;
measured changes the achieved qpos and adds a receipt).

---

## 3. What it does not prove

- **No IRL prediction.** This is a sim gate profile. It says what the sim will
  do under named constants, not what the arm will do.
- **Board pose is a session snapshot.** It uses `live/board.json`; the live
  `GET /board` authority differed by 5.3 mm z / 4.25 deg yaw (#55). The board
  frame is named, not claimed current.
- **No camera/extrinsics perturbation.** Deliberately separate and off; a camera
  error would move the *image* of the tip, not the tip.
- **No compliance, gravity droop, link bending, load or contact.** The model is
  at the joint boundary only.
- **No controller.** The live app’s lead accumulation, take-up and settle rules
  are not in the model; the gate demo is a stand-in loop.
- **Three play constants are population medians, not our rig** (shoulder_pan,
  wrist_flex, wrist_roll). They are labelled `UNMEASURED` in every receipt.
- **The deadband at P=32 is unmeasured.** The 10-count figure is from a bench
  measurement at P=16; #44 carries ~0.9 deg forward for this rig, and
  `live/play_model.json` says the rig now runs P=32. That is the honest state of
  the evidence, and it is why the deadband is a single number rather than a
  fitted one.
- **Settle is modelled Gaussian**, as the task specified. #44 notes the real
  failure is nonlinear, not Gaussian; here the nonlinearity comes from the
  play/deadband operator, while the settle draw is Gaussian. Real scatter may
  not be.
- **No IRL comparison was run.** The bare boundary (no take-up, no lead
  accumulation) is only exposed by raw joint commands with the app’s take-up
  off, which needs a `live_config` change and is outside this task. The console
  path would test the controller, not the servo boundary.

---

## 4. Files changed

- `chess_sim/servo_model.py` — new model and profiles.
- `tools/review_film.py` — `ReviewRenderer` accepts/sets an optional servo model
  and applies it in `pose()` / `frame_at_joints()`; default `None` is unchanged.
- `tools/task54_servo_profile.py` — measurement driver (repeatability, stall,
  gate demo, p-p ensemble).
- `tests/test_servo_model.py` — 15 tests.
- `reports/task54_hw_profile_20261208.json` — machine-readable runs.
- `reports/task54_hw_profile_20261208.md` — this report.

Nothing in `live/` was changed; `live_config.json` is untouched.

**Commit:** `8d1204c` (implementation + measurements)

---

## 5. Reproduce

```bash
ssh cachyos
cd /home/brian/robot-arm-sim
mkdir -p /tmp/robot-arm-sim          # the #39 tool writes its receipt there
MUJOCO_GL=egl .venv/bin/python tools/task54_servo_profile.py
MUJOCO_GL=egl .venv/bin/python tools/play_model_sim_inertness.py
MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/test_servo_model.py
```

Expected headline numbers: inertness `identical: true`; measured-rig lateral
p-p 4.327 mm, 3-D p-p 7.224 mm; 2 mm stall 0.072 mm; gate `direct` 2.096 mm →
take-up 1.372 mm median.
