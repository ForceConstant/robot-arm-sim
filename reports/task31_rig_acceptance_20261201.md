# #31 — rig acceptance for the graded lift leg

2026-12-01 08:05. Deployed `d775b11` (service restarted, new code confirmed live by a
non-moving probe: `max_dz_frac only applies to a relative (rel) move`, http 400).

## The check

Pre: `mode REMOTE`, armed, `fault None`, `estop False`, roll **+22.24 deg**,
tip z **58.60 mm** above the board.

Leg sent exactly as #31 specifies:

```json
{"mode":"rel","dx_mm":0,"dy_mm":0,"dz_mm":5.0,"tolerance_mm":1.0,"min_dz_frac":0.75}
```

## Result — refused, as the acceptance allows

```
HTTP 409
leg achieved 71% of the commanded dz (+3.56 of +5.00 mm), below min_dz_frac 0.75
tip z 58.60 -> 62.20 = +3.60 mm       roll +22.24 -> +22.24
```

The refusal agrees with the independent measurement to **0.04 mm** (app +3.555,
FK +3.60). Roll unchanged, no fault, no branch change.

**This is the change working.** Under the previous budget the leg passed silently:
`allowed = max(5.0, 0.6*5) = 5.0 mm` and the residual was 1.8 mm, so `within_goal`
was true and the caller saw a 200. A leg that rose 71% of what it was told is now an
error instead of a success.

## A new measurement worth acting on

Restoring the arm afterwards used a bare `rel dz -3.6` (no tolerance declared). It
moved **-9.30 mm**: an overshoot of **2.6x**, larger than anything in the #26c film
(1.38-1.76x).

It passed, because `max_fraction_error` only applies the descent limit when the caller
declares its own tolerance - rule 3 keeps a legacy request behaving exactly as before.
That is the conservative choice, and it is also the gap: **a bare descent can still
overshoot 2.6x and report success.**

Recommendation for a follow-up: make the downward-leg overshoot limit unconditional
rather than opt-in. It is not done here because it would change every existing descent
caller, and that is a decision with blast radius rather than a safe default.

## Arm left as found

Returned to z 57.50 against a start of 58.60 - **1.1 mm lower**, inside the 3 mm move
tolerance and limited by the move deadband (commanded +1.5 mm legs produced -0.7 mm).
Roll unchanged at +22.24, no fault, no e-stop.
