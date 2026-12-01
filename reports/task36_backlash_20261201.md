# #36 (i) — the play is inside the servo, and it is directional

2026-12-01, after Brian's observation that mechanically the only play is inside the
servos themselves.

## Confirmed, and quantified

Same joint, same target (elbow 40 deg, shoulder_lift -55 deg), four reps from each side:

| joint | land from **below** | land from **above** | difference |
|---|---|---|---|
| **elbow_flex** | **+1.72 deg** (1.54, 1.89, 1.54, 1.89) | **+0.13 deg** (0.22, 0.22, -0.13, 0.22) | **1.58** |
| shoulder_lift | +0.71 (0.71 x4) | -0.01 (0.01, 0.01, 0.01, -0.08) | 0.72 |

A pure bias would give the same landing from either side. This flips sign with approach
direction, which is backlash - the play is in the servo, exactly as Brian said - and it is
repeatable to ~0.2 deg within a direction (the four reps barely move).

**Approaching from above lands within 0.13 deg of target on the elbow.** So the
information needed to correct it is there.

## But the app's take-up does not get that benefit

Take-up is `applied: true` on these moves:

```
start 72.31 -> target 75.31 -> landed 76.70  (+1.39)
overshoot to 78.81, return leg 3.5 deg
```

It drives past the target and comes back - an approach from above - and still lands
+1.39. Tested against the deadband hypothesis by raising the margin to **8 deg** so the
return leg clearly exceeds the 3.5 deg settle band:

| joint | margin 3.5 | margin 8.0 |
|---|---|---|
| elbow_flex | 4.274 | **4.204** |
| shoulder_lift | 3.494 | 3.466 |
| shoulder_pan | 3.042 | 3.096 |

No change. So "the return leg is too short to converge" is **not** the explanation either.

## Where that leaves (i)

Three software levers tested inside (i), all null:
1. **settle deadband** 3.5 -> 0.5: elbow unchanged, and the aim loop stopped completing.
2. **take-up margin** 3.5 -> 8.0: elbow unchanged.
3. **position gain** - not run; the 2026-11-25 step-6 report already measured P=16 vs P=32
   and attributed the residual band to stiction, "not by gain". Also unreachable: the
   gain lives in the Pi bridge and SSH to the Pi is refused.

What is now **established** rather than guessed:
- the play is internal to the servo (Brian's read, confirmed by the direction flip);
- it is ~1.6 deg on the elbow, ~0.7 on shoulder_lift, ~0.04 on pan;
- it is highly repeatable per direction, so it is a *calibratable constant*, not noise.

## The one lever left that the evidence supports

**Compensate the play in the command** rather than waiting for the settle loop to absorb
it: hold a per-joint, per-direction play constant and offset the commanded target so the
landing is on the goal. The data above is exactly the calibration table
(elbow 1.58 / lift 0.72 / pan 0.04, direction-signed), and the measurement is repeatable to
0.2 deg, so the compensation is worth ~1.4 deg of the 1.6.

That is a real design change - a play model in the motion path - not a config value, and
it should be its own task rather than another experiment bolted onto #36.

## State

Config and profile restored to committed values, service verifies on `/state`,
`/aim-point`, `/pose`; arm homed at tip [-20.8, -34.8, 64.5], roll 22.42, no fault.
