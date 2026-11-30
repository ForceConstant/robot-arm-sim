# Task 34 — diagnostic film: what is the arm actually homing to?

Run 2026-11-30T15:43:48-0500 → 2026-11-30T15:44:59-0500.  Square `e4`, board-frame centre `[14.0, -14.0]` mm, ±14.0 mm box.

**Diagnostic only.** No code change, no deploy, no restart, no push, no gripper. The aim, the conversion and the overlay maths are drawn as measured; nothing is corrected.

Every frame is a composite: live wrist image (left, undistorted) with the marker-solve grid, square labels, the e4 square (white), the projected e4 centre (cyan), the `/state` aim pixel (red) and the jaw tip pixel (yellow); a top-down board map and an FK schematic (right); and a caption band with the large green/red AIM INSIDE SQUARE verdict.

## Per-frame measurements

| # | leg | cmd z | ach z | aim_board_mm | Δ dx | Δ dy | \|Δ\| mm | inside | aim px | e4 px | tip px | markers | rms px | solve |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | – | — | 64.6 | (-31.4,-76.1) | -45.4 | -62.1 | 76.9 | no | (114,266) | (346,593) | (312,262) | 2 | 1.61 | yes |
| 1 | 1/12 | 120 | 118.1 | (+14.4,-15.1) | +0.4 | -1.1 | 1.2 | **yes** | (76,266) | (27,316) | (312,262) | 7 | 1.17 | yes |
| 2 | 2/12 | 110 | 105.3 | (+14.9,-6.9) | +0.9 | +7.1 | 7.2 | **yes** | (94,266) | (24,310) | (312,262) | 5 | 1.019 | yes |
| 3 | 3/12 | 100 | 97.2 | (+14.8,-9.3) | +0.8 | +4.7 | 4.8 | **yes** | (106,266) | (26,307) | (312,262) | 5 | 0.959 | yes |
| 4 | 4/12 | 90 | 87.1 | (+14.8,-9.3) | +0.8 | +4.7 | 4.8 | **yes** | (124,266) | (29,304) | (312,262) | 4 | 1.123 | yes |
| 5 | 5/12 | 80 | 75.7 | (+14.8,-8.1) | +0.8 | +5.9 | 6.0 | **yes** | (145,265) | (48,300) | (312,262) | 2 | 0.781 | yes |
| 6 | 6/12 | 70 | 66.8 | (+14.8,-8.7) | +0.8 | +5.3 | 5.4 | **yes** | (156,265) | (52,297) | (312,262) | 2 | 0.804 | yes |
| 7 | 7/12 | 60 | 55.8 | (+14.9,-7.5) | +0.9 | +6.5 | 6.6 | **yes** | (180,264) | (76,296) | (312,262) | 2 | 1.118 | yes |
| 8 | 7/12 | 60 | 55.8 | (+14.9,-7.5) | +0.9 | +6.5 | 6.6 | **yes** | (182,264) | (76,296) | (312,262) | 2 | 1.007 | yes |
| 9 | 7/12 | 60 | 55.8 | (+14.9,-7.5) | +0.9 | +6.5 | 6.6 | **yes** | (182,264) | (76,295) | (312,262) | 2 | 0.964 | yes |
| 10 | 8/12 | 50 | 45.6 | (+14.9,-7.2) | +0.9 | +6.8 | 6.9 | **yes** | (206,264) | — | (312,262) | 1 | None | no |
| 11 | 9/12 | 40 | 35.4 | (+14.9,-7.1) | +0.9 | +6.9 | 7.0 | **yes** | (234,263) | — | (312,262) | 1 | None | no |
| 12 | 10/12 | 30 | 25.6 | (+14.9,-7.1) | +0.9 | +6.9 | 7.0 | **yes** | (264,263) | — | (312,262) | 1 | None | no |
| 13 | 10/12 | 30 | 25.6 | (+14.9,-7.1) | +0.9 | +6.9 | 7.0 | **yes** | (264,263) | — | (312,262) | 1 | None | no |
| 14 | 10/12 | 30 | 25.6 | (+14.9,-7.1) | +0.9 | +6.9 | 7.0 | **yes** | (264,263) | — | (312,262) | 1 | None | no |
| 15 | 11/12 | 20 | 16.0 | (+14.9,-7.5) | +0.9 | +6.5 | 6.6 | **yes** | (298,262) | — | (312,262) | 1 | None | no |
| 16 | 12/12 | 10 | 6.5 | (+14.8,-8.0) | +0.8 | +6.0 | 6.0 | **yes** | (336,261) | — | (312,262) | 1 | None | no |
| 17 | 12/12 | 10 | 6.5 | (+14.8,-8.0) | +0.8 | +6.0 | 6.0 | **yes** | (336,261) | — | (312,262) | 1 | None | no |
| 18 | 12/12 | 10 | 6.5 | (+14.8,-8.0) | +0.8 | +6.0 | 6.0 | **yes** | (336,261) | — | (312,262) | 1 | None | no |
| 19 | – | 120 | 118.7 | (+14.4,-15.5) | +0.4 | -1.5 | 1.6 | **yes** | (71,267) | (27,314) | (312,262) | 6 | 1.023 | yes |
| 20 | – | — | 62.9 | (-31.6,-77.0) | -45.6 | -63.0 | 77.8 | no | (106,266) | (331,593) | (312,262) | 2 | 1.076 | yes |

## Aim vs the target square

- **max \|Δ\| = 7.16 mm**, **mean \|Δ\| = 6.01 mm**, min \|Δ\| = 1.17 mm over 18 of 18 descent/hold frames.
- **18 of 18 descent/hold frames had the aim inside the ±14.0 mm square** (0 frame(s) had no aim measurement).
- No averaging hides the motion: Δdy runs from -1.1 mm at 118 mm tip to +7.1 mm at 105 mm tip, while Δdx stays +0.4…+0.9 mm.
- frames: 21; starts on HOME: True (HOME (stored pose)); ends on HOME: True (HOME (returned)).
- frames with no marker solve (grid not drawn): [10, 11, 12, 13, 14, 15, 16, 17, 18].
- faults/409: 0; wrist-branch flips refused: 0.

## Two measurements of the same point

`aim_board_mm` comes from the controller's model (FK pose + the marker-derived board plane). The cyan centre comes from the marker solve on the same image. They should land on the same pixel.

| # | tip z | aim px | e4 px (marker) | FK→e4 px | aim↔e4 (px) | ≈mm | FK↔aim (px) | FK↔marker (px) |
|---|---|---|---|---|---|---|---|---|
| 1 | 118.1 | (76,266) | (27,316) | (65,268) | 70.1 | 17.4 | 11.7 | 61.5 |
| 2 | 105.3 | (94,266) | (24,310) | (49,250) | 82.6 | 19.1 | 47.7 | 65.4 |
| 3 | 97.2 | (106,266) | (26,307) | (68,254) | 90.1 | 20.3 | 39.6 | 67.8 |
| 4 | 87.1 | (124,266) | (29,304) | (82,254) | 102.1 | 22.0 | 43.1 | 73.1 |
| 5 | 75.7 | (145,265) | (48,300) | (94,250) | 103.0 | 21.0 | 52.7 | 68.8 |
| 6 | 66.8 | (156,265) | (52,297) | (112,250) | 108.9 | 21.3 | 46.7 | 75.8 |
| 7 | 55.8 | (180,264) | (76,296) | (127,246) | 108.6 | 20.0 | 56.4 | 71.2 |
| 8 | 55.8 | (182,264) | (76,296) | (127,246) | 110.2 | 20.3 | 58.0 | 71.3 |
| 9 | 55.8 | (182,264) | (76,295) | (127,246) | 110.0 | 20.3 | 57.9 | 71.1 |

- On the image the aim marker and the projected e4 centre sit **70.1 px (≈17.4 mm) apart** at 118 mm tip and **110.0 px (≈20.3 mm)** at 56 mm tip — the gap does not close as the arm descends.
- Projecting e4 through FK instead of the marker solve moves it 61.5–75.8 px (`FK↔marker` column), so the on-screen gap is dominated by the FK/board model disagreeing with the camera, not by the aim loop.

## GIF (ffprobe)

- 1948 × 1002 px, 21 frames, 25.200000 s, 6816844 bytes

## What the arm is actually homing to

The arm is homing to the e4 SQUARE CENTRE, not to a lattice intersection: the tool axis met the board 1.2 mm from the (14, −14) mm centre at the aim leg and 6.0 mm at the floor leg (Δ (+0.8, +6.0) mm), inside the ±14.0 mm box on all 18 of 18 descent/hold frames, with max |Δ| 7.16 mm and mean 6.01 mm — that part is the controller's own model measuring itself, and the model is not the camera: on the image the same two points sit 70.1 px (≈17.4 mm) apart at 118 mm tip and 110.0 px (≈20.3 mm) at 56 mm tip; the marker solve puts e4 61.5–75.8 px from where FK puts it, so the gap is the FK/board model disagreeing with the camera, not the aim loop. What makes the aim READ as an intersection on the wrist image is the mount, not the aim: the camera is 64.56 mm off the tool axis with its optical axis 34.13° away, so the same board point appears between 236 px (at 118 mm tip) and 24 px (at 7 mm tip) from the jaw tip pixel. The film therefore settles the narrow question — the arm is not homing to a lattice intersection, it is homing to a computed square centre — and exposes the wider one: the controller and the marker solve place that same centre ≈17.4–22.0 mm apart across the descent. So the plain answer to 'what is it homing to' is a computed square centre, good to ~7 mm in the controller's own frame and ~20 mm against the camera's marker solve; this film cannot say which of those two is physically right, and that is the next question to settle.

## Mount geometry (from the calibration)

- wrist camera perpendicular offset from the tool axis: **64.56 mm**; camera z in the tool frame -13.15 mm; optical axis **34.13°** from the tool axis.