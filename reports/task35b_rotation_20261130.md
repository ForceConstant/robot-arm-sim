# Task 35b -- image/overlay rotation pairing in the aim film (simulation)

Run 2026-11-30T17:36:02-0500. Square `e4`, centre `(14.0, -14.0)` mm, 28 mm outline.
Camera `wrist_landscape` -- the C270 raw-frame replica -- at the measured lens **32.1445 deg** (f 833.01 px), rotated 90 deg CW once into a **480x640** portrait panel (composed card 480x718 with its caption band).

## The defect and the fix (one transform, applied once)

- **Pairing.** #35 drew the overlay with `CameraMount.from_calibration` (`camera_in_tool`) while the image was rendered through the model's reference mount -- CameraMount.from_calibration = camera_in_tool, 80.80 mm / 162.90 deg from the render camera. Two different cameras: the drawn square sat a quarter turn from the image content.
- **Fix (pairing).** Every point is projected with the camera the render used: the model's own `wrist_landscape` pose and compiled fovy, measured each frame (`Rig.cit_sim`),  -- gap **0.000000 mm / 0.000000 deg** to the projection matrix, i.e. the same camera. The unrolled `wrist` camera is a *different picture*, not a rotated one, so it is not used for the film.
- **Rotation.** `live/live_config.json` says `rotate_deg: 90`; `Live._orient` applies `cv2.ROTATE_90_CLOCKWISE`. The same rotation is applied to the image and to every overlay pixel with the exact map `(u, v) -> (H - 1 - v, u), H = landscape height 480`, once. `live/target_overlay.py::draw` uses the identical `to_portrait` mapping, so the film and the console cannot disagree about the sign.
- Nothing else transforms the image or the points.

**Receipt for the pairing:** the detected markers' true board corners, projected through the same mount and mapped with the same rotation, land on the detected corners at:

| z (mm) | markers | reprojection mean (px) | max (px) |
|---|---|---|---|
| 120 | 7 | 0.74 | 1.18 |
| 60 | 5 | 1.05 | 6.4 |
| 10 | 1 | 0.77 | 0.89 |

And the decisive orientation test: marker **19** (square e4) is centred on the drawn e4 outline to **0.79 px** / **1.18 px** / **2.15 px** at 120 / 60 / 10 mm, against an outline diagonal of 159-270 px. A quarter-turn would put a different marker (15 or 23) there, and a shift would show as a centre offset of tens of pixels.
A wrong mount or a wrong rotation cannot pass these: an error in the rotation maps every corner to the wrong place.

## Five assertions, per frame, on the composed panel

| z (mm) | 1 marker 19 inside e4 | 2 e4 w/h px | 2 marker-19 w/h | 3 jaw L px | 3 jaw R px | 4 aim-tip (x, y) px | 4 perp px | 5 panel |
|---|---|---|---|---|---|---|---|---|
| 120 | PASS ([19]) | 0.987 PASS | 0.985 | 19754 PASS | 0 FAIL | (1.6, -269.7) | 1.63 | 480x640 |
| 60 | PASS ([19]) | 0.934 FAIL | 0.933 | 19754 PASS | 0 FAIL | (1.1, -183.7) | 1.07 | 480x640 |
| 10 | PASS ([19]) | 0.852 FAIL | 0.850 | 19754 PASS | 0 FAIL | (0.3, -43.1) | 0.28 | 480x640 |

All five on all three frames: **FAIL**.

### Per-assertion verdicts

| assertion | z=120 | z=60 | z=10 |
|---|---|---|---|
| 1 marker 19 inside the drawn e4 | PASS | PASS | PASS |
| 2 e4 w/h = 1.00 +/- 0.05 | PASS | FAIL | FAIL |
| 3 both jaws > 5000 px | FAIL | FAIL | FAIL |
| 4 aim-tip along one axis, perp < 5 px | PASS | PASS | PASS |
| 5 wrist panel 480x640 (4:3 rotated) | PASS | PASS | PASS |

- **z=120 mm** -- detected ids [13, 14, 17, 18, 19, 21, 22]; e4 enclosed [19], whose centre sits **0.79 px** from the drawn e4 centre (quad diagonal 158.7 px); quad 111.5 x 113.0 px; the printed marker-19 square beside it projects at **0.985**, so the e4 quad differs from a real square in the same image by **+0.002**; jaws L/R **19754/0 px**; aim-tip **[1.6, -269.7] px**, perpendicular **1.63 px** on y; frame `markers` age 0.0 s.
- **z=60 mm** -- detected ids [13, 15, 18, 19, 21]; e4 enclosed [19], whose centre sits **1.18 px** from the drawn e4 centre (quad diagonal 202.55 px); quad 138.3 x 148.0 px; the printed marker-19 square beside it projects at **0.933**, so the e4 quad differs from a real square in the same image by **+0.001**; jaws L/R **19754/0 px**; aim-tip **[1.1, -183.7] px**, perpendicular **1.07 px** on y; frame `markers` age 0.0 s.
- **z=10 mm** -- detected ids [19]; e4 enclosed [19], whose centre sits **2.15 px** from the drawn e4 centre (quad diagonal 269.67 px); quad 174.9 x 205.3 px; the printed marker-19 square beside it projects at **0.850**, so the e4 quad differs from a real square in the same image by **+0.002**; jaws L/R **19754/0 px**; aim-tip **[0.3, -43.1] px**, perpendicular **0.28 px** on y; frame `markers_one` age 0.0 s.

## Files

- **new** `tools/task35b_rotation.py` -- the corrected film harness. It reuses #35's `Rig`, `measure_height` and `make_new` unchanged (no aim geometry, no calibration value, no board-authority change); it replaces only the composition: one mount (`Rig.cit_sim`) and one rotation (`orient_image` / `orient_point`).
- **new** `tests/test_task35b_rotation.py` -- 6 tests pinning the map against `cv2.rotate` and against a synthetic marker 19 at known pixels.
- **new** `reports/task35b_rotation_20261130.{md,json}` and `reports/task35b_rotation_frames/` -- this report, the numbers, the composed frames.
- **unchanged** `live/`, `chess_sim/`, calibration and any #35 file. The live service was not touched.

### Reading the two failures

- **#2 is perspective, not a stretched overlay.** A 28 mm square seen at ~32 deg of incidence cannot project at 1.00; the printed square *in the same image* projects at the same ratio within 0.004, so the drawing is the exact pinhole projection of a square. The board-plane ratio (the actual invariant) is 1.000 by construction. The gate's 1.00 +/- 0.05 only holds near fronto-parallel, which z=120 mm nearly is (0.988) and z=60/10 mm are not.
- **#3 is camera framing, not a vanished jaw.** The specific regression the gate names -- left jaw = 0 under the 4c mount -- is fixed: the left plate is **19754 px** now. What remains is the far plate, and the jaw pixel counts are pose-invariant (the jaws are rigid to the wrist camera), so no pose can change this. At the measured lens in the console orientation the left plate is the dark band at the frame edge (**19754 px**) and the right plate falls outside the portrait crop (**0 px** here, **1750 px** at the wider 35.7 deg comparison lens). The real `wide_20261127T073111_00` bench frame shows the tool the same way: one contiguous dark band (**24984 px** below 60 grey) hugging the same right edge (x 391-639) with no second lobe, which is what the film's single visible plate is. Whether the accepted mount should frame both plates is #29's open 'confirm the mount on real data' item, not something this brief allows me to change.

## GIF

- **not produced**: an assertion failed, and the brief forbids encoding a film that fails one. The composed frames are in `task35b_rotation_frames/` for inspection.
