# #36 (i) — the scatter localised: it is not the servos, it is the acceptance band

2026-12-01. `tools/task36_joint_repeat.py --step 3 --cycles 5`, one joint at a time,
from home, settle deadband at its committed 3.5 deg.

## Per joint, commanding +3.0 deg

| joint | achieved reach | error | up-spread | back-spread |
|---|---|---|---|---|
| shoulder_pan | 3.042 | +0.04 | 0.35 | 0.18 |
| shoulder_lift | 3.494 | **+0.49** | 0.08 | 0.09 |
| **elbow_flex** | **4.274** | **+1.27 (42%)** | 0.09 | 0.00 |
| wrist_flex | 3.366 | +0.37 | 0.08 | 0.09 |
| wrist_roll | 3.170 | +0.17 | 0.00 | 0.09 |

## What this says

**The servos are repeatable.** Every joint settles within 0.35 deg of its own previous
result across five visits, usually within 0.09. There is no worn-gear outlier and nothing
to replace. That eliminates the mechanical-fault line of enquiry.

**But they are not accurate.** `elbow_flex` overshoots a 3.0 deg command by **1.27 deg
(42%)**, and `shoulder_lift` by 0.49. At the elbow's lever arm, 1.27 deg is roughly
**4 mm at the tip** - which is the size of the aim error we have been chasing.

**3.5 deg is the settle deadband.** The app accepts a move as finished when the joint is
within `move_settle_deadband_deg` (3.5) of the target. So a commanded +3 can legitimately
settle anywhere in +3 +/- 3.5 and be called done. The measurements sit inside that band
and are stable within it - which is exactly the signature of a servo settling until it is
"close enough" and stopping.

So the aim error is **not noise and not perception**: it is the arm being allowed to stop
a degree or more from where it was told to go, with the elbow contributing most.

## Why this is not a one-line config change

Changing `move_settle_deadband_deg` to 0.5 made the service **refuse to start**:

```
live/app.py:4458  _RIG_HEADER = _rig_profile.enforce(mode="enforce", ...)
```

`motion.settle_deadband_deg` is a **committed static value** in
`rig_profile/static.json`. The gate caught the change and declined to run an
unregistered rig - which is the #25/#32 contract doing exactly its job, on me, in
production. The config was restored and the service is healthy again.

## The experiment that is now well-founded

Set the committed `motion.settle_deadband_deg` to **0.5** in BOTH `live_config.json` and
`rig_profile/static.json`, restart, and re-run:

1. `task36_joint_repeat.py` - does `elbow_flex` reach 3.0 deg instead of 4.27?
2. the aim repeat probe - does the 3.8-6.1 mm spread collapse?

Prediction: if the error is the acceptance band, both improve sharply. If the servo
physically cannot settle closer, the moves will start hunting or timing out and the
spread will not improve - which would be the evidence that this is a hardware floor.

Either way it is one experiment, and it is a deliberate profile change rather than a
config tweak.

## Scope

Motion authorised, small legs, every leg printed, home before and after, no gripper.
Service restored and verified: /state, /aim-point, /pose all 200.
