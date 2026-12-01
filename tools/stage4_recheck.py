#!/usr/bin/env python3
"""#1 recheck: Stage 4's estimator and gates, on the 2026-11-30 capture path.

The original harness renders `env.render(camera=Camera.WRIST)` - the perception
camera (fovy 47.0, no roll) - so its PASSED verdict was obtained on a view that is
rotated ~90 deg from the rig. This re-measures the same estimator against the same
pre-declared gates (p50 <= 1.0, p95 <= 2.0, max <= 3.0 mm) on the capture path:
`wrist_landscape`, fovy 35.6995, board from live/board.json, populated board.

Both passes of the original run are reproduced:
  clean      - the render as it is
  distorted  - the render passed through the measured C270 barrel distortion and
               back through undistort, which is what the rig actually delivers

Ground truth is the simulator's camera height above the printed plane.
"""
from __future__ import annotations

import argparse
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
import stage4_grid_metrology_common as G
from stage5_metrology import measure_grid5

GATES = {"p50_mm": 1.0, "p95_mm": 2.0, "max_mm": 3.0}
LENS = {"fx": 831.897, "fy": 833.014, "cx": 320.0, "cy": 240.0,
        "distortion": [-0.102251, 0.685733, 0.001112, 0.003239, 0.0]}


def stats(v):
    if not v:
        return {"n": 0, "p50": None, "p95": None, "max": None}
    a = np.asarray(sorted(v), float)
    return {"n": int(a.size), "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3), "max": round(float(a.max()), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--squares", default="h1,a8,b2,g8,e4,d4")
    ap.add_argument("--heights", default="120,90,60,35,20,12")
    ap.add_argument("--out", default=str(ROOT / "reports" / "stage4_recheck_20261130.json"))
    args = ap.parse_args()
    squares = [s.strip() for s in args.squares.split(",") if s.strip()]
    heights = [float(h) for h in args.heights.split(",") if h.strip()]

    r = rf.ReviewRenderer()
    env = r.scene("reference")
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_landscape")
    fovy = float(env.model.cam_fovy[cid])
    fy = 240.0 / math.tan(math.radians(fovy) / 2.0)
    K = np.array([[fy, 0.0, 320.0], [0.0, fy, 240.0], [0.0, 0.0, 1.0]])
    dist = np.asarray(LENS["distortion"], float).reshape(-1, 1)
    print(f"camera wrist_landscape fovy {fovy:.4f} fy {fy:.2f}")

    rows = []
    for sq in squares:
        for h in heights:
            r.pose(sq, h)
            rgb = np.ascontiguousarray(r.frame(sq, h))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            truth = (float(env.data.cam_xpos[cid][2]) - float(env.board.top)) * 1000.0
            for pname in ("clean", "distorted"):
                if pname == "clean":
                    det = gray
                else:
                    det = G.undistort_image(G.distort_image(gray, K, dist), K, dist)
                g4 = G.measure_grid(det, K)
                g5 = measure_grid5(det, K, pitch_policy="stage4_first")
                for tag, res in (("stage4", g4), ("stage5", g5)):
                    ok = bool(res.get("ok"))
                    err = (float(res["plane_distance_mm"]) - truth) if ok else None
                    rows.append({"square": sq, "tip_mm": h, "pass": pname, "est": tag,
                                 "truth_mm": round(truth, 2), "ok": ok,
                                 "err_mm": None if err is None else round(err, 3),
                                 "reason": res.get("reason")})
            a = rows[-4:]
            print(f"  {sq:2s} tip {h:3.0f} truth {truth:6.1f} | clean s4 "
                  f"{a[0]['err_mm'] if a[0]['ok'] else 'no'} | dist s4 "
                  f"{a[2]['err_mm'] if a[2]['ok'] else 'no'}")

    report = {"camera": "wrist_landscape", "fovy_deg": fovy,
              "gates": GATES, "squares": squares, "heights_mm": heights, "rows": rows}
    verdicts = {}
    print()
    for est in ("stage4", "stage5"):
        for pname in ("clean", "distorted"):
            sel = [abs(x["err_mm"]) for x in rows
                   if x["est"] == est and x["pass"] == pname and x["ok"]]
            n_all = len([x for x in rows if x["est"] == est and x["pass"] == pname])
            st = stats(sel)
            passed = (st["n"] > 0 and st["p50"] <= GATES["p50_mm"]
                      and st["p95"] <= GATES["p95_mm"] and st["max"] <= GATES["max_mm"])
            verdicts[f"{est}/{pname}"] = {"stats": st, "measured": st["n"], "of": n_all,
                                          "gate": "pass" if passed else "fail"}
            print(f"  {est:7s} {pname:10s} n={st['n']:2d}/{n_all:2d}  p50={st['p50']}  "
                  f"p95={st['p95']}  max={st['max']}  gate={'PASS' if passed else 'FAIL'}")
    report["verdicts"] = verdicts
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
