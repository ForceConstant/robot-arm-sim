# Task 26c — one continuous descent film: HOME → aim e4 → 10 mm

Run 2026-11-30T14:26:46-0500 → 2026-11-30T14:28:40-0500.  Board pose (`live/board.json`): `{'x_mm': -11.5, 'y_mm': -37.72, 'z_mm': 423.77, 'yaw_deg': -165.5}`.

**One square (e4), one continuous path.** No deploy, no restart of `robot-live`, no change to `live/app.py`, no gripper, no push.

Every leg printed, dry-run checked (wrist-branch gate) and sent. Each frame is a composite: live wrist view (left) + FK schematic (right) + caption and a height bar against the 10 mm target.

## Descent table

| frame | leg | commanded z (mm) | achieved z (mm) | lattice | markers | pitch px | RMS px |
|---|---|---|---|---|---|---|---|
| 0 | –/12 | — | 63.4 | yes 60.6 mm | 2 | 136.5 | 1.02 |
| 1 | 1/12 | 120 | 117.7 | yes 108.3 mm | 7 | 115.5 | 1.026 |
| 2 | 2/12 | 110 | 105.1 | yes 94.8 mm | 5 | 122.5 | 1.08 |
| 3 | 3/12 | 100 | 97.2 | yes 87.0 mm | 4 | 129.5 | 1.161 |
| 4 | 4/12 | 90 | 87.3 | yes 75.7 mm | 4 | 136.5 | 1.406 |
| 5 | 5/12 | 80 | 75.7 | yes 67.5 mm | 3 | 150.5 | 1.376 |
| 6 | 6/12 | 70 | 66.8 | yes 54.9 mm | 2 | 157.5 | 1.316 |
| 7 | 7/12 | 60 | 55.8 | yes 45.5 mm | 2 | 171.5 | 0.981 |
| 8 | 8/12 | 50 | 45.8 | yes 31.5 mm | 0 | 189.0 | 0.453 |
| 9 | 9/12 | 40 | 35.9 | yes 21.4 mm | 1 | 203.0 | 0.464 |
| 10 | 10/12 | 30 | 26.1 | yes 18.4 mm | 1 | 220.5 | 0.657 |
| 11 | 11/12 | 20 | 16.0 | yes 1.5 mm | 1 | 238.0 | 0.706 |
| 12 | 12/12 | 10 | 6.7 | yes 5.7 mm | 1 | 220.5 | 1.213 |
| 13 | 12/12 | 10 | 6.7 | no — homography only 4 inliers | 1 | 210.0 | None |
| 14 | 12/12 | 10 | 6.7 | yes 9.5 mm | 1 | 213.5 | 0.609 |
| 15 | –/12 | 120 | 118.7 | yes 111.5 mm | 7 | 112.0 | 1.765 |
| 16 | –/12 | — | 63.3 | yes 49.0 mm | 3 | 136.5 | 1.198 |

**Lattice cutoff:** the first refusal in descent order is at 6.7 mm tip (commanded 10 mm, "homography only 4 inliers"), after a produced estimate at 6.7 mm; it then produced again on 1 of 1 later hold frame(s), so the drop-out is intermittent at the floor, not a clean height cutoff.

Band colours: 16 green (estimate), 1 amber (refused), 0 red (no markers).

**Commanded vs achieved:** the measured tip sits 1.3–4.9 mm below the commanded z (mean 3.5 mm over every moved frame); the 10 mm leg measured 6.7 mm tip.

## Motion integrity

- faults/409 recorded: **0**; wrist-branch flips refused: **0**.
- frames: 17; filmed HOME start: HOME (stored pose); filmed return: HOME (returned).

## GIF (ffprobe)

- 1272 x 602 px, 17 frames, 20.400000 s, 2889163 bytes

## What the film shows

One continuous arm path from the stored HOME pose (63 mm tip) aims at e4 and steps down in even legs to 7 mm while the wrist camera films the board each leg: the lattice produced a height on 13 of 14 descent/hold frames, so the film shows exactly where the grid estimate holds and where it stops.
