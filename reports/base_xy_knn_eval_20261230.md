# Real base-centre detection — weighted kNN k=6 (2026-12-30)

Model: leakage-free top-down square-centred residual features, type known
(`tools/base_xy_model.py`), inference uses inverse-distance-weighted kNN over
the same type with k=min(6, n) (`tools/infer_base_xy.py`).

All figures are leave-one-view-out on the 46 labelled real frames.

| Evaluation | Median | Mean | Within 2 mm | Max |
|---|---:|---:|---:|---:|
| vs each frame's human click | 1.07 mm | 1.41 mm | 40/46 | 5.04 mm |
| vs placement consensus (same piece/placement) | 0.36 mm | 0.51 mm | **46/46** | 1.54 mm |

The six placements are repeated views of one fixed piece position. Their
per-view human-click spread is median 0.61-1.94 mm by piece, max 4.44 mm, so the
placement consensus is the better estimate of the physical center. Against that
consensus every one of the 46 views is inside 2 mm.

Files updated: `tools/base_xy_model.py`, `tools/infer_base_xy.py`,
`live/base_xy_model.json` (sample cache), `reports/base_xy_leakagefree_eval.json`.

## Important correction: new placement (z60 approach frame)

The raw z60 approach frame (`reports/task61_approach_e5_20261219/1_z60.jpg`)
is from a later session where the pawn sits near square centre. The visible
base centre unprojects to about **(16.0, 14.3) mm**, while the kNN model
predicted **(9.98, 10.89) mm** — about **6.9 mm** away.

The 46-frame LOOV was multiple views of six fixed placements, not new
placements. It measures view-repeatability of a remembered placement, not
localisation of a moved piece. The 2 mm result above must not be used as an
unseen-placement accuracy claim. A real fix needs varied-placement labels and
a model that estimates the offset from the image rather than returning the
nearest training placement.

## Bug fix: rectified-image y sign

`base_xy_model.image_features` used `cy = n/2 + sy*PPMM`; in the rectified
top-down image rows run board +y downward, so the crop was centred on the
mirrored square (all-zero for e5). Fixed to `cy = n/2 - sy*PPMM`.
After the fix, weighted kNN k=6 LOOV is median **0.81 mm**, mean **1.19 mm**,
38/46 within 2 mm, max 4.62 mm — but this is still repeated views of fixed
placements. On the new z60 approach frame it predicts (9.7, 12.0) mm vs the
apparent actual center near (16, 14) mm; new-placement localization is not
solved yet.
