# #36 option (i) — the settle deadband is NOT the cause

2026-12-01. Hypothesis: the 3.8-6.1 mm aim spread comes from `move_settle_deadband_deg`
3.5 accepting a move that stopped a degree short, with `elbow_flex` (+1.27 deg, 42%)
contributing most because of its lever arm.

Test: set the deadband to **0.5** in `live_config.json`, rebuild the rig profile so the
static value and its manifest agree (`tools/rig_profile_build.py --write --deep` under
`ROBOT_GRIPPER=cad_parallel ROBOT_WRIST_CAMERA=reference`), restart, re-run both probes.

## Result - no change, and the aim got worse

| joint | +3 deg commanded, deadband 3.5 | deadband 0.5 |
|---|---|---|
| shoulder_pan | 3.042 | 3.044 |
| shoulder_lift | 3.494 | 3.538 |
| **elbow_flex** | **4.274** | **4.238** |
| wrist_flex | 3.366 | 3.358 |
| wrist_roll | 3.170 | 3.170 |

The elbow still overshoots by 1.24 deg. Tightening the acceptance band changed nothing.

And the aim repeat probe returned **no results at all** at 0.5: with that band, moves
never settle and the loop does not complete. So the tighter band is strictly worse.

## What this establishes

- The `elbow_flex` overshoot is **not** the acceptance band. The servo settles ~1.2 deg
  past a 3 deg command and the app's tolerance is irrelevant to that.
- The 3.5 deg band is doing necessary work: it is what lets a move finish at all on this
  hardware.

So the ~4 mm aim error is the arm **settling short under load**, not a tolerance setting.
The likely mechanism is the position gain (`position_p = 32`) and gravity: the elbow
carries the most mass and sags furthest, which is why it is the worst joint and why the
error is systematic rather than random.

## Option (i) is therefore not a config change

The remaining lever inside (i) is the **servo position gain** (`motion.position_p`, also a
committed static, written to the servos on every bus open) - or mechanically compensating
the elbow's sag. Both are profile-level changes and both need the same rebuild path this
attempt used, which now has a known-good recipe.

## What I got wrong, and the cost

Two service outages during this experiment, both mine:
1. editing a static value without its manifest - `RigProfileMismatch`, correctly refused;
2. rebuilding without the reference env - the builder refused on a fovy mismatch, leaving
   config and profile disagreeing and the service crash-looping until I reverted.

`is-active` reported "activating" while nothing listened on 8080; the honest check is the
endpoint, not the unit state. Both times the guard caught a real mistake rather than
causing one, and both are now documented.

## State at the end

Profile restored to the committed files, config back to 3.5, service verifies on
`/state`, `/aim-point`, `/pose`. Arm homed by an explicit joint move to the configured
home (because `POST /home` returns 500 with a JSONDecodeError inside its own handler -
separate defect, not yet raised).

## Recommendation

Stop treating this as a tuning problem. Next either:
- **test the gain** (`position_p` 32 -> 48 or 64) through the same rebuild path, which is
  the last honest lever inside (i); or
- accept the mechanism and move to **(ii)**, gating on a distribution over repeats.
