# Piece-localisation keypoint corpus — corrected 2026-12-30

Brian spotted that the old sim pawn did not match the approved pieces. Rebuilt
the keypoint corpus with the approved printed Dubrovnik set and the real wrist
camera geometry, then retrained the same 3-conv heatmap model (fresh weights;
the original checkpoint was never saved).

## Corpus defects fixed

- `tools/sim_keypoint_corpus.py` used `AppearanceConfig(piece_set='br_v4')`.
  `br_v4` pawn is **80 mm tall × 42 mm wide**, yellow wood-textured.
  Approved printed Dubrovnik pawn (`piece-assets-v9`; v5 pawn OBJ identical) is
  **23.2 mm tall × 15.7 mm wide**, white.
- `BOARD_Z = 0.4444` while the board playing surface is **0.4332 m** (pieces
  floated 11.2 mm).
- `FOVY = 47°` vs the real wrist camera **32.14°** (calibration fy=833.0).
- The corpus used a zero-roll look-at camera; the real e5 captures have
  **37–95° camera roll** about the optical axis from wrist orientation.
- Corpus camera envelope widened to cover the measured views: height
  0.10–0.15 m, stand 0.07–0.105 m, bearing ±0.9 rad; roll ±π.
- Board is built at `BoardConfig(yaw=0.0)` so piece/crop coordinates are in the
  same marker-layout frame as `Board.solve`.

## Corpus and model

- Output: `.private/sim_corpus/kp_printed_v1/keypoints.npz`
- 2,303 samples (64 squares × 6 pieces × 6 offsets, minus one out-of-crop);
  36 e5 samples held out.
- `fovy=32.1445`, `board_z=0.4332`, `piece_set=printed`.
- Fresh 3-conv heatmap net, 2,267 non-e5 training samples, 70 epochs.

## Results (mm, same pixel-error × range / focal convention)

| Evaluation | Median |
|---|---:|
| Sim e5 holdout (36 samples) | **1.38** (mean 4.08, max 21.25) |
| Sim single matched e5 view (real pose/FOV) | **1.06** |
| Real e5 views (8) | **11.11** (range 10.0–12.8) |
| Real all 46 labelled frames | **12.45** |

The original saved model reported **12.98 mm** over all 46 real frames. The
corrected corpus therefore reproduces the same real error; the wrong piece set,
height, FOV and missing roll were real defects, but fixing them did not close
the sim-to-real gap. The remaining dominant error is image appearance/domain
transfer (matte white printed pieces on a dark real board vs crisp sim render;
real lens blur/noise/distortion and lighting). The simple retrained net is also
brittle on some exact real poses rendered in sim (all-8 matched-pose sim median
15.63 mm), so the 36-sample sim holdout median is the more representative sim
number, not the single matched view.

## Next

Treat the earlier 12.98 mm conclusion as unchanged rather than invalidated:
fair correction gives 12.45 mm. The next lever is realistic appearance
randomisation / real-image adaptation, not more geometry or labels.

## Soft-focus follow-up (same day)

Added optional per-image Gaussian blur to `sim_keypoint_corpus.py` and generated
`.private/sim_corpus/kp_printed_blur_v1` with sigma 0.3–1.8 px (median 1.02).
Retrained the same 3-conv net on 2,267 non-e5 samples, 70 epochs, e5 held out:

| Evaluation | Sharp corpus | Soft-focus corpus |
|---|---:|---:|
| Sim e5 holdout (36) | 1.38 | 2.03 |
| Real e5 (8) | 11.11 | 13.81 |
| Real all 46 | 12.45 | 13.86 |

Blur augmentation alone did not improve real transfer; predictions still land
outside the piece silhouette. The blur-trained loss also finished higher
(0.00265 vs 0.00233). Next levers are contrast/noise/lens distortion and/or a
localisation formulation less dependent on crisp appearance (e.g. silhouette /
base geometry), not more blur alone.

## Correction: matched-pose sweep renderer bug (same day)

The earlier "all-8 matched-pose sim median 15.63 mm" result was invalid: the
render script created a new MuJoCo/Egl renderer per view, and from the second
view onward the images were corrupted noise (case 1 was pure noise). Re-rendering
all eight views with one renderer gives valid images.

Corrected matched-sim results:
- 3-conv soft-focus model: matched 8-view median ~3.43 mm (range 0.56-6.02), random e5 holdout 2.03 mm.
- Larger 4-conv model, blur corpus, 100 epochs: random e5 holdout 0.79 mm, matched 8-view median 4.18 mm, real all-46 14.63 mm.
- Larger 4-conv model, blur+aim corpus (`--aim-mm 0.028`), 100 epochs: random e5 holdout 0.91 mm, matched 8-view median 5.10 mm, real all-46 12.47 mm.
- Oracle decoder audit (same decoder on ideal Gaussian targets): sub-pixel bias ~0.26 px median, max 0.77 px; coordinate/crop round-trip checked via matching real labels.

So the random sim holdout now reaches <1 mm with the larger model, but the
matched real-pose sim suite remains ~4-5 mm. This is a pose-coverage/generalization
issue, not blur or decoder arithmetic. Aim offsets of ±28 mm were added because
real views aim up to 25 mm off square centre; that alone did not fix matched
views. Next: targeted non-e5 pose-neighbourhood training and a distribution-aware
acceptance gate.

## Light-direction sweep (same day)

The corpus already randomized key-light azimuth (0-2π), elevation (0.5-1.2 rad)
and intensity (0.35-1.0), but it changed `light_dir` without updating
`light_pos` and did not store the light parameters.

Lighting is a real sensitivity: using the big aim model on the matched e5 view
and sweeping 16 key-light directions (azimuth 0-315° in 45° steps, elevation
30/60°) gave errors from **0.77 to 11.20 mm** (median 2.58 mm). Low-elevation
side lighting produced errors around the real 11.24 mm. The matched comparison
image used the scene default light, not a matched light.

The generator now updates `light_pos` consistently with `light_dir` and stores
`light_az`, `light_el` and `light_intensity` per sample for future corpora.

## Corrected-light big-model run (same day)

Regenerated `kp_printed_light_v1` with the `light_pos` fix and the same
soft-focus/aim settings (2,304 samples), then trained the 4-conv model for 100
epochs:

| Evaluation | Result |
|---|---:|
| Random e5 holdout (36) | **1.75 mm median** (mean 3.03, max 14.84) |
| Matched 8 real-pose sim views | **3.53 mm median** (0.54-9.49) |
| 16-direction light sweep on matched view | **3.92 mm median**, max 11.74 |
| Real e5 (8) | 14.05 mm median |
| Real all 46 | 17.25 mm median |

Random sim holdout is now below 2 mm, but the matched real-pose suite and light
sweep are not. Correcting lighting alone did not close that gap; next is targeted
non-e5 pose-neighbourhood coverage and a p50/p95 acceptance gate.
