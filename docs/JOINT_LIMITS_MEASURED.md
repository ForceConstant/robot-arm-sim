# Measured joint hard stops

Measured 2026-12-04 on the garage mount, by probing each joint into its mechanical stop.
Raw numbers and per-approach detail: `reports/task52_hard_stops_20261204.json`.

| joint | direction | measured stop | spread | software limit | error |
|---|---|---|---|---|---|
| `shoulder_pan` | **+** | **87.91°** | 0.35° | 121.38° | **+33.47° too permissive** |
| `shoulder_pan` | − | −108.70° | 0.09° | −108.99° | 0.29° |
| `shoulder_lift` | − | −107.12° | 0.00° | −107.05° | −0.07° (agrees) |
| `elbow_flex` | − | −95.54° | 0.17° | −96.68° | 1.14° |
| `elbow_flex` | + | **94.61°** | 0.09° | 94.75° | 0.14° |
| `shoulder_lift` | + | not measured | — | 108.64° | — |
| `wrist_flex` | both | not measured | — | −104.59…98.79° | — |
| `wrist_roll` | both | camera-calibrated instead | — | ±90° | — |

## The one that matters: `shoulder_pan` +

The arm physically stops at **87.91°** but the software allows **121.38°**. Every command in that
33° window drives the servo into a blocked position: the encoders hold still while the model
believes the joint travelled. A move that lands with pan in that window ends with the model and
the metal disagreeing by up to 33°, in the horizontal plane, silently.

That is a candidate explanation for the long-standing "the sim says it moved 0.5 mm, the arm went
5 mm the other way" reports, and unlike the play and take-up mechanisms it is not small.

The other three measured stops agree with their software limits to within about 1°, which is why
the error looked like noise rather than a systematic fault.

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
