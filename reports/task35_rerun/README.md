# #35 re-run — aim continuity on the 2026-11-30 capture path

Square `c3` (the square the rig's view is actually centred on), tip 120 -> 10 mm,
12 steps. Camera `wrist_landscape`, fovy 35.6995, board `live/board.json`
(-11.5, -37.72) mm / -165.5 deg, pose by IK from the converted home pose.
Aim, overlay, target square and the render all read the same compiled camera and
the same board.

## Result

| | before (superseded path) | after |
|---|---|---|
| aim inside the target square | **9 / 12** | **11 / 12** |
| median aim error | **25.48 mm** | **0.60 mm** (2.96 px) |
| 30 / 20 / 10 mm | **target lost** | 3.07 / 0.02 / 0.17 px |
| 60 mm | 21.70 mm | **0.01 px** |

The "aim disappears when we get close" symptom is gone. The deepest heights are
now the *most* accurate, which is the opposite of before.

## The remaining defect is the solver, not the aim

Every step with a large error is a solver branch flip, visible in the joints:

| tip | lift | elbow | tilt | aim error |
|---|---|---|---|---|
| 120 | **-8.36** | **-2.09** | 4.71 | 34.5 px |
| 110 | -3.95 | -2.98 | 1.22 | 8.3 px |
| 100 | **-22.59** | **22.64** | **13.30** | 88.0 px |
| 90 | **-16.00** | **19.58** | **8.56** | 50.0 px |
| 80 | -2.92 | 8.71 | 0.02 | 0.42 px |
| 70..10 | smooth | smooth | <0.15 | **0.01 - 0.07 px** |

`5.65` pan and `-70.23` roll are constant throughout, so the camera does not
rotate; it *translates* when the solver jumps branches, which moves the target
square across the frame. On one branch the aim is exact.

## Artefacts
- `c3_aim_continuity.gif` — encoded by `tools/review_film.py`, delta `pose`,
  identity diff 0 px, 640x518, 12 frames, 7.0 s
- `wrist/` overlay stills, `third/` third-person stills (viewing only)
- `report.json`, `film_metrics.json`
