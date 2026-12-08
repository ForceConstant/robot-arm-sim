# Task #44 — SO-ARM101 / STS3215 repeatability: what does the community actually measure?

Research date: 2026-12-08. Task type: reading/research only — no code, config, servo setting or repo file was changed. No project code was run.
Our comparator: `reports/task36_repeatability_20261201.md` + `task36_joint_repeat.json` (read over SSH from `cachyos`).

---

## Bottom line

**(a) Normal — and slightly better than the median, not worse.** Our 3.8–6.1 mm peak-to-peak tip scatter over 4–5 repeats sits between the community's measured one-side figure (median 3.6 mm 95 % radius, 280 arms) and its any-side figure (median 9.2 mm, same arms), so we are in the middle of the pack for an arm that re-approaches a pose from varying directions, and clearly worse than what the same hardware achieves when every target is approached from one side. The only direct tip-level, multi-arm measurement the community has (holdcheck, 518 SO-100/101 arms with a tip figure, drawn from 647 measured) shows a 2.5× spread between those two regimes — our per-joint data shows the same thing: a commanded 3.0° joint step repeats to 0.0–0.44° spread, but the aim loop's few-millimetre corrective moves fall inside the servo's ~0.9° no-motion band and do not.

So this is not a rig fault, not a calibration fault, and not worse than the hardware. It is the platform behaving as the platform behaves when asked for sub-degree joint corrections. **Recommendation: (i) mechanism/path fix, not a raised tolerance** — see the recommendation section.

---

## Evidence table

Every row: number, method/lever arm, sample, date, link. Rows marked **unusable** are kept only to show what exists and why it cannot be used.

| # | Claim | Number | Lever arm / method | Sample | Source date | Link |
|---|---|---|---|---|---|---|
| 1 | Lost motion per joint, median (servo output shaft) | shoulder_pan 0.75°; shoulder_lift 0.79°; elbow_flex 2.59°; wrist_flex 1.14°; wrist_roll 0.73° | Play operator fitted to settled follower error at the end of every leader hold, split by arrival direction; from existing teleop recordings | 371 SO-100/101 arms | 2026-11 (v0.5.3 docs) | https://github.com/CyberNative-AI/holdcheck |
| 2 | Settle scatter, sd median | 0.20 / 0.42 / 0.42 / 0.26 / 0.13° (same joint order) | Gaussian sd of free-hold settles | 126–224 arms per joint | 2026-11 | same |
| 3 | **Tip 95 % sideways placement radius, one-side approach** | **p50 3.63 mm** (p10 1.82, p25 2.49, p75 5.11, p90 7.04) | Per-joint play+scatter through SO-101 tool-point Jacobian at 64 table poses, 13–25 cm in front of base, tool down | **280 arms** (all 5 joints measured) | 2026-11 | same |
| 4 | **Tip 95 % radius, any-side approach** | **p50 9.23 mm** (p10 6.58, p25 7.50, p75 11.92, p90 16.10) | same | 280 arms | 2026-11 | same |
| 5 | 2026 re-sample (one recording per author) | one-side 3.35 mm; any-side 9.70 mm | same method | 239 arms with tip figure | 2026-11 | same |
| 6 | Combined comparison table | one-side 3.5 mm; any-side 9.5 mm | same method | 518 arms with tip figure | 2026-11 | same |
| 7 | Single STS3215 repeatability | **±0.3 mm = 0.17° ≈ 2 encoder counts** | Dial indicator, 10 cm vertical lever, 20-step increments, 3 cycles each direction × 3 iterations; **spring probe compensates slack**; unloaded | **n = 1 servo** | ~2025-09 (page undated; circulated 2025-10-14) | https://robonine.com/testing-of-feetech-sts3215-servomotor-backlash-repeatability-and-torque/ |
| 8 | Single STS3215 measured backlash | **0.87°** (1.3 mm at 86 mm lever) vs datasheet ≤0.5° | Dial indicator, 86 mm lever, ~30 g rubber-band preload, free play | n = 1 servo, 1:345 gearing | ~2025-09 | same |
| 9 | Backlash → tip conversion, stated by the tester | 0.8° base play ≈ **6 mm tip side-to-side at full extension** | 0.87° applied at 441 mm model reach (0.87° × 441 mm ≈ 6.7 mm; they used ~400 mm) | 1 arm | ~2026-10 | https://robonine.com/so-arm101-vs-so-arm102-bench-test/ |
| 10 | SO-ARM101 mean estimated tip error, stock | **12.8 mm** | Joint-encoder readings at 5 unloaded poses per arm, default LeRobot PID; no external metrology | 1 arm, 5 poses | ~2026-10 | same |
| 11 | Gear-train alternatives | STS3235 ≈ 0.4° backlash (steel gears, alu case); STS3250 ≈ 0.3° | Same dial-indicator free-play method | n = 1 each | ~2026-10 | same |
| 12 | STS3215 firmware/loop dead zone | **command < 10 encoder counts → no motion** (≈0.88°) | Bench observation, single servo, position mode | n = 1 | ~2025-09 | https://robonine.com/testing-of-feetech-sts3215-servomotor-backlash-repeatability-and-torque/ |
| 13 | STS3215 dead-zone **register** default | CW Dead Zone reg 26 = 1; CCW reg 27 = 1 (count) | Register table transcription; **vendor/community register fact, not a measurement** | — | undated | https://github.com/commanderfun/STS3215/blob/main/REGISTER_REFERENCE.md |
| 14 | LeRobot SO-follower defaults | P = 16, I = 0, D = 32 written at every connect; gripper Max_Torque_Limit 500 / Protection_Current 250 / Overload_Torque 25 | Source code `SOFollower.configure()`; **does not touch dead-zone, acceleration or Max_Torque_Limit on arm joints** | — | main branch, fetched 2026-12-08 | https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py |
| 15 | Direction-dependent settling at P=16 | "commanding the same goal position from different approach directions lands the arm at different physical positions"; P=32 fixes it. No mm/deg published in the issue | send_action → settle 1 s → read Present_Position; approach from ±20 normalized units | 1 SO-ARM100 | 2026-04-17 | https://github.com/huggingface/lerobot/issues/3400 |
| 16 | P=16 vs P=32 collection error (weak method) | 63 ticks vs 26.7 ticks "from target" (≈5.5° vs 2.3° joint) | Whole-collection mean absolute error, method not specified; **usable only as directionally consistent, not as a repeatability figure** | 1 arm, 2 collections | 2026-05-13 (comment on) | https://github.com/huggingface/lerobot/issues/3400 |
| 17 | Practitioner summary of stock SO-101 | "~1° of servo backlash, fine for cm-level tasks"; "treat sub-0.1 mm claims on sub-$5k arms as marketing until you measure them" | Expert opinion, no measurement | — | 2026-10-17 | https://toruowo.github.io/blog/posts/2026-10-17-setting-up-a-robot-manipulator.html |
| 18 | Reseller spec | "±1 mm repeatability" | Store spec table; **no method, no lever arm, contradicted by every measurement above** — **unusable as measured data** | — | 2026-07-12 | https://www.roboticscenter.ai/learn/robot-arm-comparison-2026 |
| 19 | Measurement-method caveat | Dial indicators "can introduce enough probing force to distort the measurement"; most servos have only a single output-shaft encoder | Peer-reviewed instrument paper | — | 2026 (DOI 10.1016/j.ohx.2026.e00767) | https://www.hardware-x.com/article/S2468-0672(26)00027-1/fulltext (abstract via Europe PMC) |
| 20 | **Our rig** (for comparison) | **3.8–6.1 mm p-p** tip aim error; joint 3.0° step spread 0.00–0.44° | 5 repeats per configuration, 4 configurations, live aim path, three hypotheses eliminated | 1 arm, 4–5 per config | 2026-12-01 | local: `reports/task36_repeatability_20261201.md` |

### Conversions, shown

- robonine's ±0.3 mm at a 10 cm lever = atan(0.3/100) = **0.17°**, i.e. 2 counts at 0.0879°/count. Their own text agrees.
- 0.87° at 86 mm = 1.31 mm (their 1.3 mm ✓). At 250 mm that same play is **3.8 mm**; at 300 mm, 4.6 mm; at 400 mm, 6.1 mm.
- Our 3.8–6.1 mm p-p at an assumed 250 mm lever ≈ **0.87–1.40° p-p**, which brackets holdcheck's median one-side radius (3.63 mm ⇒ ~1.0°) and sits well below its any-side radius (9.23 mm ⇒ ~2.6°).
- Our joint-step spread 0.44° at 250 mm ≈ **1.9 mm** — the same order as holdcheck's per-joint settle scatter (0.13–0.42°).

---

## Answers to the five questions

### 1. What repeatability is reported at the tool tip?

**Almost nobody publishes a bench number at the tip. One group publishes a tip number derived from 647 arms' recordings, and it is the best available answer.**

- holdcheck (CyberNative AI) measures per-joint lost motion and settle scatter in existing LeRobot teleop datasets and projects them through the SO-101 tool-point Jacobian at 64 table poses (13–25 cm in front of the base, tool down). Median **95 % sideways radius: 3.6 mm if every target is approached from the same side, 9.2 mm from any side** (280 arms with all five joints; combined 2025+2026 table 518 arms → 3.5 / 9.5 mm).
- robonine's bench test of a complete SO-101 reports **12.8 mm mean estimated tip error** at 5 unloaded poses with default LeRobot PID — but that is inferred from joint encoders, not external metrology, and n = 1.
- robonine's single-servo horn measurement is **±0.3 mm at 100 mm** (0.17°), which is *not* a tip figure and is measured with the mechanical slack compensated by a spring probe.

**Limits.** holdcheck's tip figures are explicitly a **lower bound**: the STS3215 encoder is on the output shaft, so horn screws, printed link fit and link bending are excluded; the arm's own stiffness adds on top (robonine measures 7.5 mm tip drop under 300 g on a stock PLA SO-101 at full extension — a *load* effect, not repeatability, but the same printed structure). holdcheck is also a teleop-hold analysis, not a scripted repeatability rig, and the tool is published by an AI-run company — the method and code are open and reproducible, and the same numbers were posted independently in two hardware/software GitHub issues ([SO-ARM100 #181](https://github.com/TheRobotStudio/SO-ARM100/issues/181), [lerobot #3400](https://github.com/huggingface/lerobot/issues/3400)), but there is no third-party replication.

### 2. What deadband do people run, what does LeRobot set, does anyone lower it, what did it buy?

Three different things get called "deadband" here, and conflating them is the main trap:

1. **The register.** STS3215 has CW/CCW Dead Zone registers (26/27), default **1 count = 0.088°** (assuming the register unit is one encoder count, as the community transcription implies; the vendor manual PDF was not read, so treat the exact unit as unconfirmed). LeRobot's `SOFollower.configure()` writes operating mode, P, I, D and gripper torque limits — **it never writes the dead-zone registers, nor acceleration, nor arm-joint torque limits**. So every LeRobot SO-101 runs the factory dead zone.
2. **LeRobot's gain.** P = 16, I = 0, D = 32 by default — half the Feetech factory P of 32. issue #3400 documents that at P = 16 the loop cannot overcome static friction for small errors, producing a direction-dependent settling band; the maintainers kept 16 as the default (PR #4142 made it configurable) rather than raising it, to avoid shaking.
3. **The observed no-motion band.** robonine measures **no motion for commands below ~10 counts (0.88°)** on the bench. That is *not* the 1-count register — it is friction plus a soft position gain, i.e. item 2 expressed in counts.

**Does anyone lower the register?** No report found of anyone lowering CW/CCW Dead Zone on an SO-101, and it would be worth almost nothing: 1 → 0 count buys 0.088° (and only if the unit is a count). The money is in item 3. The one measured before/after is a P = 16 → 32 collection in #3400 (63 vs 26.7 ticks mean absolute error), which is directionally consistent but methodologically weak — a whole-collection average, not a settle test. **No one publishes a clean "P=32 buys X mm at the tip" number.**

**Limits.** The 10-count band is n = 1 servo, one bench, unloaded. It is consistent with #3400's mechanism but has not been replicated across units. Register semantics come from a community transcription of the Feetech manual, not the vendor PDF.

### 3. Do people compensate backlash, and how? Is our `backlash_take_up_deg = 3.5` a known technique?

**Yes — two techniques, both matching ours conceptually.**

- **Software take-up / play correction.** holdcheck ships `playfix.py`: it aims **half each joint's fitted play past the target in the direction of travel**, with 2-count hysteresis on direction so a jittering held command does not flip it. On replayed recordings, a correction fitted on one recording and applied to another brings any-side placement to **1.02× the one-side figure** (122 arms) and beats an offset-only correction on 89 % of arms. That is the same idea as our "drive past the target by 3.5° then command the target", except it is sized per joint from measured play and is roughly half-band, not a fixed 3.5°.
- **Mechanical preload.** robonine's engineer demonstrated a dual-servo pre-tensioned rope linkage that removes the play entirely — mechanical, not software.

**Direction dependence is the dominant effect and is well documented.** holdcheck's headline finding is that approach direction matters more than anything else an owner controls (9.2 → 3.6 mm); #3400 independently reports direction-dependent landing at P = 16; our own report shows it is what is left after eliminating calibration bias, the stall rule and board re-solve noise.

**Caveats for our 3.5°.** (i) holdcheck deliberately withholds correction above 60 counts (5.3°) and applies at most 30 counts (2.6°) per joint — 3.5° is above their tested range. (ii) Their correction is **untested on a physical arm**: overshoot/hunting on reversal and interaction with the position gain are unknown. (iii) 3.5° is a *fixed* constant; if the real per-joint play differs (community medians 0.7–2.6°), a fixed 3.5° over-drives some joints and under-drives others — which is exactly a mechanism for run-to-run scatter when arrival direction varies. Our report's own framing ("depending on arrival direction") matches this.

### 4. Does a 2–4 mm translation command land repeatably for anyone?

**Nobody reports landing a 2–4 mm tip move repeatably, and the mechanics say why.** At a ~250 mm lever, 2–4 mm is **0.46–0.92° at the joint = 5–10 encoder counts**. That is at or inside the measured ~10-count no-motion band of the servo at P = 16. A command in that range is not a small move; it is a command the loop may not act on at all, and whether it acts depends on which side of the friction the joint is sitting on.

This is consistent with every data point we have: our 3.0° joint steps (34 counts) repeat to 0.0–0.44° spread, while our few-millimetre aim corrections do not; holdcheck's hold recipe asks people to move joints by "a few degrees (roughly 2 to 6)" — not by millimetres — because smaller holds are below what can be resolved from the encoder; and the community consistently works at cm-level tolerances (Toru Lin: "fine for cm-level tasks").

**So we are not alone in failing to make small moves repeatable — we are the only ones trying to.** That is the key reframe.

### 5. Is the gear train the floor?

**Largely yes, for direction-independent accuracy — and the gear train is measurably the cheapest lever after approach direction.**

- Measured free play on the 1:345 STS3215 is **0.87°**, vs a ≤0.5° datasheet claim, on metal gears. That play is inside the gearbox, downstream of the encoder, so no software can observe it — software can only pre-load it if direction is known.
- Gear changes move the floor: STS3235 (steel gears) ≈ 0.4°, STS3250 ≈ 0.3° — roughly **half to a third** of the STS3215's play. robonine's SO-ARM102 (mixed 3235/3250 + stiffer links) claims ~2× positioning accuracy against the 101.
- The printed structure is a *separate* floor: 7.5 mm tip drop under 300 g at full extension on stock PLA, 3.4 mm with PET-CF links and 2.4 mm at 100 % infill. That is compliance, not backlash, but it means the tip error budget is not servo-only.
- holdcheck's figures exclude horn/link play entirely and are "a lower bound at the tool", which is an explicit acknowledgement that the mechanical train above the encoder can only make it worse.

**Plastic vs metal:** the STS3215 as used on SO-101 is a metal-gear servo (robonine: "multi-stage metal gearbox", and they damaged brass gears in durability testing). We found **no** measured plastic-gear STS3215 variant data, and no report of plastic gears being used on a stock SO-101. Durability of the brass train under sustained load is a separate reported weakness, not a repeatability number.

---

## Recommendation

**(i) Mechanism fix — change the path and the gain, not the tolerance.** Reasoning:

1. Evidence says **2.5× is available for free**: same-side approach takes the community median from 9.2 mm to 3.6 mm. Our aim loop re-aims, so each correction can arrive from either side; that is the any-side regime. A consistent approach direction per axis (or per aim iteration) is a code/path change, not a hardware purchase, and it is the single largest term.
2. Our fixed `backlash_take_up_deg = 3.5` is larger than every community median play figure (0.7–2.6°) and above the range holdcheck was willing to correct (≤5.3° overall, ≤2.6° applied). **Sizing take-up per joint from measured play, and to half-band rather than a fixed 3.5°, is a concrete, low-risk experiment** — and it is the one thing that could turn our 3.8–6.1 mm into the ~3.6 mm one-side regime.
3. **P = 16 → 32** is the second candidate: #3400 documents the mechanism and the fix, and it halves the observed settle error in the one (weak) before/after. It carries a known shaking risk, so test it on a single joint with a settle test before adopting.
4. Only if 1–3 do not get under the gate is the gear train the next buy (STS3235/3250, ~0.3–0.4° play vs 0.87°).

**(iii) accept the tolerance is not supported**: there is evidence the platform can do materially better than 3.8–6.1 mm, so raising the gate would be premature.

**Separately, (ii) is unavoidable regardless**: a gate of "max ≤ 3.0 mm, single sample" cannot be validated against a distribution whose 95 % radius is ~3.6 mm even in the best (one-side) regime. The gate must be a repeat-based statistic (e.g. p95 of N repeats, or median of 5), because a single sample cannot distinguish 3.0 mm capability from 3.0 mm luck. That is a measurement-design fix on top of the mechanism fix, not a substitute for it.

---

## What could not be verified

- **LeRobot Discord** — not searchable/inaccessible from here; likely the largest body of hands-on small-move experience, so this is the biggest gap. Not guessed at.
- **Reddit r/lerobot / r/robotics** — returned bot-block pages and JSON 403s. The visible snippet ("Industrial Robots get 0.06mm repeatability") is comparison chatter, not SO-101 data.
- **HardwareX full text** (DOI 10.1016/j.ohx.2026.e00767) — publisher and DOAJ both Cloudflare-403; only the abstract was read via Europe PMC. Abstract reports method, no numbers. Its method caveat (probing force distorts dial-indicator readings) is recorded above.
- **ScienceDirect mirror** of the same paper — 403.
- **No independent bench tip-level repeatability measurement of a stock SO-101 exists in public sources that we could find.** Two groups produce tip numbers: Robonine (n = 1 arm, encoder-inferred) and CyberNative/holdcheck (647 arms, derived from recordings, lower bound). Neither is a metrology-lab repeatability test. **This absence is itself the finding.**
- **No published per-joint play measurement of our specific arm**, so the "3.5° vs measured play" comparison uses community medians, not our hardware. Measuring our own play per joint (holdcheck will do it from a 3-minute teleop hold recording, or a dial-indicator test) is the obvious next read-only step.
- **Drift within a session / over hundreds of cycles** — holdcheck explicitly says it did not measure this; #181 asked and got no answer. Our 4–5 repeats cannot see it.
- Dates on the Robonine pages are month-level ("In September", undated bench page); dates above are inferred from the page text and from SO-ARM100 issue #134 posting the same table on 2025-10-14.
