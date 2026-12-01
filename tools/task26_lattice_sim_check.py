#!/usr/bin/env python3
"""#26 spot-check: does the edge lattice give a height where markers do not?

#3 established that h1, a8, b2 and g8 have 0-1 detectable markers at grasp height
on a populated board, so the marker solve has nothing to work with there.  The
edge lattice uses the 28 mm printed squares instead, which are visible whether or
not a marker is occluded.

Renders the capture path (tools/review_film.py: wrist_landscape, fovy 35.6995,
real board) and measures each frame both ways:

  * lattice  - tools/stage5_metrology.measure_grid5 (pitch_policy stage4_first)
               and the Stage-4 raw tools/stage4_grid_metrology_common.measure_grid
  * markers  - chess_sim.fiducials.detect_markers count

Ground truth is the simulator's camera height above the printed plane, which is
exact by construction.  So unlike #26 on the real rig (no datum), here the error
is a true error.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import review_film as rf
from chess_sim import fiducials
import stage4_grid_metrology_common as G
from stage5_metrology import measure_grid5

SQUARES = ["h1", "a8", "b2", "g8", "e4", "d4"]
HEIGHTS = [120, 90, 60, 35, 20, 12]


def main() -> int:
    r = rf.ReviewRenderer()
    env = r.scene("reference")
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_landscape")
    fovy = float(env.model.cam_fovy[cid])
    fy = 240.0 / math.tan(math.radians(fovy) / 2.0)
    K = np.array([[fy, 0.0, 320.0], [0.0, fy, 240.0], [0.0, 0.0, 1.0]])
    print(f"camera wrist_landscape fovy {fovy:.4f} fy {fy:.2f}")

    rows = []
    for sq in SQUARES:
        for h in HEIGHTS:
            r.pose(sq, float(h))
            rgb = np.ascontiguousarray(r.frame(sq, float(h)))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            truth = (float(env.data.cam_xpos[cid][2]) - float(env.board.top)) * 1000.0

            dets = fiducials.detect_markers(rgb)
            g4 = G.measure_grid(gray, K)
            g5 = measure_grid5(gray, K, pitch_policy="stage4_first")
            e4_ = (float(g4["plane_distance_mm"]) - truth) if g4.get("ok") else None
            e5_ = (float(g5["plane_distance_mm"]) - truth) if g5.get("ok") else None
            rows.append({
                "square": sq, "tip_mm": h, "cam_height_mm": round(truth, 2),
                "markers": len(dets), "marker_ids": sorted(d.marker_id for d in dets),
                "stage4_ok": bool(g4.get("ok")), "stage4_mm": round(float(g4["plane_distance_mm"]), 2) if g4.get("ok") else None,
                "stage4_err_mm": None if e4_ is None else round(e4_, 2),
                "stage5_ok": bool(g5.get("ok")), "stage5_mm": round(float(g5["plane_distance_mm"]), 2) if g5.get("ok") else None,
                "stage5_err_mm": None if e5_ is None else round(e5_, 2),
                "n_segments": g4.get("n_segments"),
                "reason4": g4.get("reason"), "reason5": g5.get("reason"),
            })
            print(f"  {sq:2s} tip {h:3d}  truth {truth:6.1f}  markers {len(dets):2d}  "
                  f"s4 {'ok ' if g4.get('ok') else 'no '} {str(rows[-1]['stage4_err_mm']):>8}  "
                  f"s5 {'ok ' if g5.get('ok') else 'no '} {str(rows[-1]['stage5_err_mm']):>8}")

    out = ROOT / "reports" / "task26_sim_check_20261130.json"
    out.write_text(json.dumps({"camera": "wrist_landscape", "fovy_deg": fovy,
                               "squares": SQUARES, "heights_mm": HEIGHTS,
                               "rows": rows}, indent=2) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
