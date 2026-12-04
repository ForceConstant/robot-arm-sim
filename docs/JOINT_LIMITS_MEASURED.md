# Measured joint hard stops

Measured 2026-12-04 on the garage mount, by probing each joint into its mechanical stop.
Raw numbers and per-approach detail: `reports/task52_hard_stops_20261204.json`.

| joint | direction | measured stop | spread | software limit | error |
|---|---|---|---|---|---|
| `shoulder_pan` | **+** | **116.97°** | 0.09° | 121.38° | 4.43° |
| `shoulder_pan` | − | −108.70° | 0.09° | −108.99° | 0.29° |
| `shoulder_lift` | − | −107.12° | 0.00° | −107.05° | −0.07° (agrees) |
| `elbow_flex` | − | −95.54° | 0.17° | −96.68° | 1.14° |
| `elbow_flex` | + | **94.61°** | 0.09° | 94.75° | 0.14° |
| `shoulder_lift` | + | not measured | — | 108.64° | — |
| `wrist_flex` | both | not measured | — | −104.59…98.79° | — |
| `wrist_roll` | both | camera-calibrated instead | — | ±90° | — |

## The one that mattered, and the two false stops

`shoulder_pan +` is the only stop that is meaningfully inside its limit: **116.97° measured,
121.38° allowed**, so ~4.4° of travel can be commanded that the metal will refuse. Every other
measured stop agrees with its limit to within ~1°.

Two readings had to be thrown away first, and both looked exactly like a hard stop:

* **`shoulder_pan +` at 87.91°** - measured with the tool hanging down, the jaw fouls the **leader
  arm**. Presses crawl (5.63 -> 2.82 -> 0.97 -> 0.00 deg) with the tip steady. Pointing the jaw up
  (`wrist_flex -94.5`) frees it and pan then travels to 116.97.
* **`elbow_flex +` at 58°** - the jaw meets the arm. Swinging `wrist_flex` to its opposite extreme
  lets the elbow reach 94.61, within 0.14° of its limit.

The lesson generalises: **a stall is not a stop until the neighbouring joints are posed so the tool
is clear**, and the tell is that a stall from self-collision does not move the tip while a genuine
stop usually arrives after the joint has slowed.

The planner clamps `shoulder_pan +` to **116.5°** via `joint_limit_overrides` in `live_config.json`.
The bridge's own limits are left untouched (they come from the lelab calibration and would overwrite
a file edit), and an override can only ever narrow what the bridge reports.

## Not yet measured, and why

* `elbow_flex +` lowers the tool into the board (tip 116 → 21 mm), and `shoulder_lift +` lowers
  the arm into the table. From the mounted posture these presses hit furniture before the joint
  hits metal. They need a posture where the press lifts or swings the tool through free air;
  the sim sweep (`/tmp/sim_postures.py`) is the search for one.
* `wrist_roll` is calibrated by camera (`POST /wrist/zero`, `POST /wrist/pan-zero`), not by
  pressing, per Brian 2026-12-04.

## How to re-measure

Follow the `arm-hard-stop-calibration` skill: bounded probe presses (`probe: true`), 6° at a time,
in the direction that lifts the tool, three approaches from 12° inside, stop datum = two
consecutive sub-0.2° presses while the command keeps advancing. A press that stops moving *while*
`tip_mm[2]` slides toward the board plane is furniture contact, not a stop — record it as no stop.

## Sim posture search (before pressing, per Brian 2026-12-04)

Checked in MuJoCo on the 6-DOF arm model against the table top (z = 430 mm), using each link's
`xpos_z - rbound` as a conservative lower bound and a 10 mm margin. The `so101:base` geoms are
excluded: the base clamps below the table top by design, so including it makes every pose fail.

* **elbow_flex + : clear to +95°** from the home posture (lift −13, wrist 95, any roll). The tool
  never comes within 10 mm of the table across the whole range.
* **shoulder_lift + : reachable only to about +90°** (best case wrist −95, elbow −60); the software
  limit is 108.64, so 90…108 is hidden behind the table while the arm is mounted.
* Lowering the wrist toward 0 or raising the lift closes the window quickly: at wrist 0 / lift 20
  the elbow only reaches 55–80°.

### The elbow "+58 stop" was the jaw hitting the arm

Pressing elbow + from the home posture stalls at ~58 deg with `blocked=true` and the tip still
50 mm up. That is **not** a stop and **not** furniture: the jaw is meeting the arm. Swinging the next
joint, `wrist_flex`, to its opposite extreme (-94) frees it, and the elbow then walks straight
through 58 to a genuine stop at **94.61 deg over three approaches (spread 0.09)** - within 0.14 deg
of the committed limit.

So the posture rule for elbow + is: wrist_flex at the opposite extreme first. With the wrist left at
home (+95) the self-collision reproduces every time.

### The earlier elbow discrepancy note

Sim says elbow + is geometrically clear to +95, but on hardware the + press crawls and stalls at
**about +58°** (`moved 3.96 → 2.20 → 0.96` with `blocked=true`) while the tip is still 50 mm above
the board — so it is not furniture. Either the elbow + mechanical stop really is near +58 (in which
case the commit limit of 94.75 is ~36° too permissive, the same class of error as `shoulder_pan +`),
or something outside the collision model — a cable, or a link pair the proxies miss — is resisting.
Not resolved; needs a visual check at the stalled pose.

## Pan zero offset (measured -3.25 deg, 2026-12-04)

The range midpoint of `shoulder_pan` is **3.76 deg**, but with the arm set to that midpoint Brian
judged it clearly off to the right. Stepping pan in 1 deg presses, **-3.25 deg reads straight
ahead**, an implied zero offset of about **7.01 deg**.

This is recorded, not wired: nothing in the kinematics applies a pan offset, so the number is a
measurement only. Applying it would shift every pan target by ~7 deg, so it should be confirmed
against the marker-derived board frame before it is used for aiming.

## Saved pose: `midpoint`

The range-midpoint pose, with pan trimmed to where Brian judged the arm straight ahead, is stored in
`live/poses.json` as **`midpoint`** and is runnable from the controls (`POST /pose/run {"name":"midpoint"}`):

```
shoulder_pan -3.25   shoulder_lift 3.82   elbow_flex 2.15
wrist_flex   -2.68   wrist_roll   0.18    gripper   49.71
```

It is a stored pose, not the home pose: `home_joints` in `live_config.json` is unchanged, so `/home`
still returns the working pose above the board.

### Cross-check of the pan zero (camera)

Two independent measurements now agree:

| method | pan that reads "straight" |
|---|---|
| operator eyeball | -3.25 deg |
| wrist-camera marker tilt null (roll held at 0.7) | -4.80 (fit) / -5.19 (verified) |

They agree within about **2 deg**, and both sit roughly **7-8 deg** below the range midpoint of
3.76 deg, so the pan zero offset is **about 7.5 deg (range 7.0-8.8)**.

The first camera attempt gave +15.12 and looked like a 18 deg disagreement: the camera sees
`pan + wrist_roll + mount`, and the home pose carries roll 22.2 deg against 0.18 deg in the pose the
operator judged. Holding roll fixed brought the two methods together, which is the useful lesson —
a camera tilt null is a measurement of roll and pan *together*.

### The offset is applied in the kinematics

`pan_zero_offset_deg` in `live_config.json` (currently **-4.1**) is subtracted at the pan joint
inside `ArmKinematics.fk`, so the model treats the arm as pointing along the board axis at servo pan
-4.1 deg. `fk` is the single geometry choke point and IK solves through it, so pose readout and IK
targets share one convention without conversions on the command path.

Two things to keep in mind:

* **`fk` works in radians.** The offset is in degrees and must be converted
  (`math.radians(self.pan_offset_deg)`). Subtracting it raw applied ~235 deg of rotation and moved
  the flange 298 mm - caught by a before/after comparison, which is why that check exists.
* **This corrects the geometry, not the display.** `GET /pose` and the controls still report servo
  angles, so "pan 0" in the UI is 4.1 deg left of square. Offsetting the reported value is a
  separate change.

Set `pan_zero_offset_deg: 0` to revert.
