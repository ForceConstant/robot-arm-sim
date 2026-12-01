#!/usr/bin/env python3
"""#39: which knob recovers the two failing regimes, and is the recovered value true?

Sweeps lmin (segment-length floor), ortho_tol (VP orthogonality gate) and
min_points on the capture path, scoring every estimate against the simulator's
camera height.  The point is the smallest change that recovers the failing frames
WITHOUT breaking the ones that already work, and to verify recovery is accurate
rather than merely non-empty.

Detection is cached per frame: LSD runs once at the lowest lmin and the length
filter is applied per combination, which reproduces detect_segments(gray, lmin=...)
exactly (verified) and costs 12 detections instead of 576.
"""
from __future__ import annotations
import itertools, json, math, sys, time
from pathlib import Path
import cv2, mujoco, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import review_film as rf
import stage4_grid_metrology_common as G

CASES = [("a8", 120.0), ("a8", 60.0), ("g8", 90.0), ("g8", 60.0), ("g8", 35.0),
         ("g8", 20.0), ("g8", 12.0), ("a8", 35.0), ("h1", 12.0), ("b2", 12.0),
         ("e4", 60.0), ("d4", 60.0)]
GRID = {"lmin": [35.0, 25.0, 18.0, 12.0], "ortho_tol": [0.05, 0.15, 0.35, 0.6],
        "min_points": [6, 5, 4]}
CACHE_LMIN = 6.0


def main() -> int:
    t0 = time.perf_counter()
    r = rf.ReviewRenderer(); env = r.scene("reference")
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_landscape")
    fovy = float(env.model.cam_fovy[cid]); f = 240.0 / math.tan(math.radians(fovy) / 2)
    K = np.array([[f, 0, 320.0], [0, f, 240.0], [0, 0, 1]])

    frames = {}
    t_detect = 0.0
    for sq, h in CASES:
        r.pose(sq, h)
        gray = cv2.cvtColor(np.ascontiguousarray(r.frame(sq, h)), cv2.COLOR_RGB2GRAY)
        truth = (float(env.data.cam_xpos[cid][2]) - float(env.board.top)) * 1000.0
        t1 = time.perf_counter()
        cache = G.detect_segments(gray, lmin=CACHE_LMIN)
        t_detect += time.perf_counter() - t1
        frames[(sq, h)] = (gray, truth, cache)
    print(f"fovy {fovy:.4f} f {f:.2f}  cases {len(CASES)}  "
          f"detection {t_detect:.1f}s total ({t_detect/len(CASES):.2f}s/frame)", flush=True)

    out, jl = [], ROOT / "reports" / "task39_knob_sweep.jsonl"
    jl.write_text("")
    t_lat = 0.0
    for lmin, otol, mp in itertools.product(GRID["lmin"], GRID["ortho_tol"], GRID["min_points"]):
        rows = []
        for (sq, h), (gray, truth, cache) in frames.items():
            t1 = time.perf_counter()
            res = G.measure_grid(gray, K, lmin=lmin, ortho_tol=otol, min_points=mp, segs=cache)
            t_lat += time.perf_counter() - t1
            ok = bool(res.get("ok"))
            hom = res.get("homography") or {}
            rows.append({"sq": sq, "h": h, "ok": ok,
                         "err": None if not ok else round(float(res["plane_distance_mm"]) - truth, 2),
                         "rms": None if not ok else hom.get("rms_px"),
                         "n": None if not ok else hom.get("n_points"),
                         "reason": res.get("reason")})
        rec = {"lmin": lmin, "ortho_tol": otol, "min_points": mp, "rows": rows}
        out.append(rec)
        with jl.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        errs = [abs(x["err"]) for x in rows if x["ok"]]
        print(f"  lmin {lmin:5.1f} ortho {otol:4.2f} minpt {mp}: {len(errs)}/{len(rows)}  "
              f"median {np.median(errs) if errs else float('nan'):6.2f}  "
              f"max {max(errs) if errs else float('nan'):6.2f}", flush=True)
    (ROOT / "reports" / "task39_knob_sweep.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nlattice time {t_lat:.1f}s over {len(out)*len(frames)} calls "
          f"({t_lat/(len(out)*len(frames))*1000:.0f} ms each); "
          f"total {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
