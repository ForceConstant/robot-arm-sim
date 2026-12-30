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
