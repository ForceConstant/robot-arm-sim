# #36 — where the per-attempt spread comes from (three hypotheses eliminated)

2026-12-01. Same pose, e4@50, repeated. Every attempt run through the live aim path.

| configuration | runs (aim error mm) | peak-to-peak | median | max |
|---|---|---|---|---|
| baseline, 6 iterations | 0.10 0.32 0.51 0.64 3.91 | 3.81 | 0.51 | 3.91 |
| 20 iterations | 4.40 0.20 4.70 4.41 | 4.5 | 4.41 | 4.70 |
| 20 iterations, two-stall rule | 1.30 1.32 0.86 5.70 | 4.84 | 1.31 | 5.70 |
| 20 iterations, **board frame frozen** | 1.39 7.31 1.22 3.50 6.11 | **6.09** | 3.50 | **7.31** |

## Eliminated

1. **Calibration (#29).** A calibration error is a fixed bias and would repeat. This does not repeat.
2. **The aim loop's stall rule.** Requiring two consecutive non-improving steps instead of one did not reduce the spread (3.81 -> 4.84 mm). Kept because it is the more defensible rule, not because it fixed anything.
3. **Board re-solve noise.** Freezing the board frame to a single solve made it *worse* (4.84 -> 6.09 mm, max 7.31). If the moving target were the cause, freezing would have collapsed the spread. It did not.

## What is left

The variance is in **how the arm responds to a small corrective move**. Each aim iteration commands a translation of a few millimetres; the achieved move differs run to run by more than the command itself. The mechanism now sits between:

- backlash take-up (`backlash_take_up_deg 3.5`) depending on arrival direction,
- the settle deadband (`move_settle_deadband_deg 3.5`),
- servo settle at `speed_scale 0.3`.

The aim loop cannot converge through that because each correction lands inside the noise, which is also why it stalls or exhausts iterations.

## Consequence for the acceptance gate

`max <= 3.0 mm at every height`, measured as a **single sample**, is not achievable while one pose varies by 3.8-6.1 mm peak-to-peak. Options, and this is an acceptance-criteria decision:

- **(i)** reduce the mechanism's scatter (take-up/deadband work), then the gate is meaningful again;
- **(ii)** measure each height as a distribution over repeats (e.g. p95 of N) and gate on that;
- **(iii)** raise the tolerance to the mechanism's actual capability and say so.

The one thing I would not do is keep tuning the loop: three hypotheses have now been tested and eliminated, and each attempt has cost real bugs.

## Scope

Motion authorised. Arm left homed, roll 22.24, no fault. Service healthy: /state, /aim-point, /pose all 200.
