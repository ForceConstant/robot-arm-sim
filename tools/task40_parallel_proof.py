#!/usr/bin/env python3
"""#40 acceptance: does the harness reproduce the serial result, and how much faster?

Reference is the stored serial sweep (reports/task39_knob_sweep.jsonl) - 48
combinations x 12 frames = 576 measurements, taken in one process in 22m44s.

This runs the same 576 measurements through the harness:
  stage 1  render the 12 frames once, into FrameCache
  stage 2  measure every combination in a worker pool, resumable via JsonlSink

and asserts the numbers are identical.  Parallelism that changes the answer is
not a speed-up, it is a bug.
"""
from __future__ import annotations

import itertools, json, math, sys, time
from pathlib import Path
import cv2, mujoco, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import review_film as rf
import sim_harness as H
import stage4_grid_metrology_common as G

CASES = [("a8", 120.0), ("a8", 60.0), ("g8", 90.0), ("g8", 60.0), ("g8", 35.0),
         ("g8", 20.0), ("g8", 12.0), ("a8", 35.0), ("h1", 12.0), ("b2", 12.0),
         ("e4", 60.0), ("d4", 60.0)]
GRID = {"lmin": [35.0, 25.0, 18.0, 12.0], "ortho_tol": [0.05, 0.15, 0.35, 0.6],
        "min_points": [6, 5, 4]}
REFERENCE = ROOT / "reports" / "task39_knob_sweep.jsonl"


def _worker(job: dict) -> dict:
    st = H._WORKER_STATE
    cache = H.FrameCache(st["cache_path"])
    K = st["K"]
    rows = []
    for sq, h in CASES:
        key = H.FrameCache.key("reference", {"square": sq, "tip_mm": h},
                               "wrist_landscape", st["lens"], (640, 480))
        gray = cache.get(key)
        truth = st["truth"][f"{sq}@{h}"]
        res = G.measure_grid(gray, K, lmin=job["lmin"], ortho_tol=job["ortho_tol"],
                             min_points=job["min_points"],
                             segs=G.detect_segments(gray, lmin=6.0))
        ok = bool(res.get("ok"))
        rows.append({"sq": sq, "h": h, "ok": ok,
                     "err": None if not ok else round(float(res["plane_distance_mm"]) - truth, 2),
                     "reason": res.get("reason")})
    return {"lmin": job["lmin"], "ortho_tol": job["ortho_tol"],
            "min_points": job["min_points"], "rows": rows}


def main() -> int:
    workers = H.worker_count(int(sys.argv[1]) if len(sys.argv) > 1 else None)
    t0 = time.perf_counter()

    # ---- stage 1: render once
    r = rf.ReviewRenderer(); env = r.scene("reference")
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_landscape")
    lens = float(env.model.cam_fovy[cid])
    f = 240.0 / math.tan(math.radians(lens) / 2)
    K = np.array([[f, 0, 320.0], [0, f, 240.0], [0, 0, 1]])
    cache_path = ROOT / "reports" / "_cache" / "task40_proof.npz"
    cache = H.FrameCache(cache_path)
    truth = {}
    t_render = time.perf_counter()
    for sq, h in CASES:
        r.pose(sq, h)
        gray = cv2.cvtColor(np.ascontiguousarray(r.frame(sq, h)), cv2.COLOR_RGB2GRAY)
        cache.put(H.FrameCache.key("reference", {"square": sq, "tip_mm": h},
                                   "wrist_landscape", lens, (640, 480)), gray)
        truth[f"{sq}@{h}"] = (float(env.data.cam_xpos[cid][2]) - float(env.board.top)) * 1000.0
    cache.save()
    stage1 = time.perf_counter() - t_render

    # ---- stage 2: measure every combination in parallel
    jobs = [{"lmin": a, "ortho_tol": b, "min_points": c}
            for a, b, c in itertools.product(GRID["lmin"], GRID["ortho_tol"], GRID["min_points"])]
    sink = H.JsonlSink(ROOT / "reports" / "_cache" / "task40_proof.jsonl",
                       key=lambda d: f"{d['lmin']}|{d['ortho_tol']}|{d['min_points']}",
                       restart=True)
    pending = jobs
    t_meas = time.perf_counter()
    results = H.parallel_map(_worker, pending, workers=workers,
                             state={"cache_path": str(cache_path), "K": K,
                                    "lens": lens, "truth": truth}, chunk=1)
    for rec in results:
        sink.append(rec)
    stage2 = time.perf_counter() - t_meas
    total = time.perf_counter() - t0

    # ---- equivalence against the serial run
    ref = {}
    for line in REFERENCE.read_text().splitlines():
        rec = json.loads(line)
        ref[(rec["lmin"], rec["ortho_tol"], rec["min_points"])] = rec["rows"]
    checked = bad = 0
    for rec in results:
        rows = ref[(rec["lmin"], rec["ortho_tol"], rec["min_points"])]
        for new, old in zip(rec["rows"], rows):
            checked += 1
            if new["ok"] != old["ok"] or new["err"] != old["err"]:
                bad += 1
                print(f"  MISMATCH {rec['lmin']}/{rec['ortho_tol']}/{rec['min_points']} "
                      f"{new['sq']}@{new['h']}: {new['ok']}/{new['err']} vs {old['ok']}/{old['err']}")
    print(f"\nworkers {workers}")
    print(f"stage 1 render {len(CASES)} frames   {stage1:7.2f} s")
    print(f"stage 2 measure {len(jobs)*len(CASES)} cells {stage2:7.2f} s")
    print(f"total                                {total:7.2f} s   (serial run was 1362.4 s)")
    print(f"speed-up {1362.4/total:6.1f}x")
    print(f"equivalence vs serial: {checked-bad}/{checked} identical")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
