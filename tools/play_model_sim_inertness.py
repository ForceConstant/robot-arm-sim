#!/usr/bin/env python3
"""Task 45: prove the play model changes nothing on the simulator's side.

The play constants exist because the real servos have backlash.  The simulator's
arm is rigid, so the compensation must be exactly inert there - and "must" is not
a proof.  This re-runs the #39 baseline knob combination on the same 12 frames and
compares every field against the stored sweep row, byte for byte in the numbers.

If the play model ever leaked onto the sim path (a shared import, a default that
loads the calibration), this would move: ``measure_grid`` is deterministic.

    .venv/bin/python tools/play_model_sim_inertness.py
"""
from __future__ import annotations

import json, math, pathlib, sys, tempfile
from pathlib import Path

import cv2, mujoco, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import review_film as rf                      # noqa: E402
import stage4_grid_metrology_common as G      # noqa: E402

BASELINE = {"lmin": 35.0, "ortho_tol": 0.05, "min_points": 6}
STORED = ROOT / "reports" / "task39_knob_sweep.jsonl"
# Generated receipts go to tmp, never into the tracked tree (cleanup plan §5).
OUT = (pathlib.Path(tempfile.gettempdir()) / "robot-arm-sim"
       / "play_model_sim_inertness.json")


def stored_baseline() -> dict:
    for line in STORED.read_text().splitlines():
        rec = json.loads(line)
        if all(rec.get(k) == v for k, v in BASELINE.items()):
            return rec
    raise SystemExit(f"no baseline row in {STORED}")


def measure() -> dict:
    r = rf.ReviewRenderer(); env = r.scene("reference")
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_landscape")
    fovy = float(env.model.cam_fovy[cid]); f = 240.0 / math.tan(math.radians(fovy) / 2)
    K = np.array([[f, 0, 320.0], [0, f, 240.0], [0, 0, 1]])
    rows = []
    for sq, h in [(c[0], c[1]) for c in
                  [("a8", 120.0), ("a8", 60.0), ("g8", 90.0), ("g8", 60.0), ("g8", 35.0),
                   ("g8", 20.0), ("g8", 12.0), ("a8", 35.0), ("h1", 12.0), ("b2", 12.0),
                   ("e4", 60.0), ("d4", 60.0)]]:
        r.pose(sq, h)
        gray = cv2.cvtColor(np.ascontiguousarray(r.frame(sq, h)), cv2.COLOR_RGB2GRAY)
        truth = (float(env.data.cam_xpos[cid][2]) - float(env.board.top)) * 1000.0
        res = G.measure_grid(gray, K, **BASELINE)
        ok = bool(res.get("ok"))
        hom = res.get("homography") or {}
        rows.append({"sq": sq, "h": h, "ok": ok,
                     "err": None if not ok else round(float(res["plane_distance_mm"]) - truth, 2),
                     "rms": None if not ok else hom.get("rms_px"),
                     "n": None if not ok else hom.get("n_points"),
                     "reason": res.get("reason")})
    return dict(BASELINE, rows=rows)


def main() -> int:
    want = stored_baseline()
    got = measure()
    diffs = []
    for a, b in zip(want["rows"], got["rows"]):
        if a != b:
            diffs.append({"stored": a, "now": b})
    errs = [abs(r["err"]) for r in got["rows"] if r["ok"]]
    report = {"harness": "#39 baseline knob combination, 12 frames",
              "config": BASELINE, "identical": not diffs, "differing_cases": diffs,
              "coverage": f"{len(errs)}/{len(got['rows'])}",
              "median_mm": round(float(np.median(errs)), 2) if errs else None,
              "max_mm": round(max(errs), 2) if errs else None,
              "stored_sha": __import__("hashlib").sha256(
                  json.dumps(want, sort_keys=True).encode()).hexdigest()[:16],
              "now_sha": __import__("hashlib").sha256(
                  json.dumps(got, sort_keys=True).encode()).hexdigest()[:16]}
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in
                      ("identical", "coverage", "median_mm", "max_mm")}, indent=1))
    if diffs:
        for d in diffs[:5]:
            print("  DIFF", d)
        return 1
    print("reproduced the stored #39 baseline exactly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
