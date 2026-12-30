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
