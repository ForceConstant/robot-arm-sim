#!/usr/bin/env python3
"""#39: does a VP prior from the known board pose recover the two failing regimes?

Threshold tuning is dead (see the knob sweep): every loosening bought a 100-180 mm
blunder presented as valid.  This tests the structural candidate instead - predict
the two board vanishing points from the board yaw and the camera orientation, and
use them where the frame cannot support its own estimate.

The prior carries **orientation only**.  The camera's standoff is deliberately not
an input, so the height still comes from the lattice pitch.  The test that matters
is therefore not "does it return" but "does it stay accurate when the prior's
orientation is wrong", which is what happens when FK drifts on the real rig.
"""
from __future__ import annotations

import json, math, sys
from pathlib import Path

import cv2, mujoco, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import review_film as rf
import stage4_grid_metrology_common as G

CASES = [("a8", 120.0), ("a8", 60.0), ("a8", 35.0), ("g8", 120.0), ("g8", 90.0),
         ("g8", 60.0), ("g8", 35.0), ("g8", 20.0), ("g8", 12.0),
         ("h1", 12.0), ("b2", 12.0), ("e4", 60.0), ("d4", 60.0)]
YAW_ERR_DEG = [0.0, 0.5, 1.0, 2.0]
DIST_ERR = 1.15   # FK distance drifted +15% when gating
LMINS = [35.0, 18.0]


def main() -> int:
    r = rf.ReviewRenderer(); env = r.scene("reference")
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_landscape")
    fovy = float(env.model.cam_fovy[cid])
    f = 240.0 / math.tan(math.radians(fovy) / 2)
    K = np.array([[f, 0, 320.0], [0, f, 240.0], [0, 0, 1]])
    yaw = float(env.board.yaw)
    print(f"fovy {fovy:.4f} f {f:.2f}  board yaw {math.degrees(yaw):.2f} deg")

    frames = {}
    for sq, h in CASES:
        r.pose(sq, h)
        gray = cv2.cvtColor(np.ascontiguousarray(r.frame(sq, h)), cv2.COLOR_RGB2GRAY)
        truth = (float(env.data.cam_xpos[cid][2]) - float(env.board.top)) * 1000.0
        R = np.asarray(env.data.cam_xmat[cid], float).reshape(3, 3).copy()
        frames[(sq, h)] = (gray, truth, R)

    rows = []
    for lmin in LMINS:
        for yaw_err in YAW_ERR_DEG:
            errors, covered = [], 0
            per_case = []
            for (sq, h), (gray, truth, R) in frames.items():
                cache = G.detect_segments(gray, lmin=6.0)
                vp = G.predicted_vps(K, yaw + math.radians(yaw_err), R)
                res = G.measure_grid(gray, K, lmin=lmin, segs=cache, vp_prior=vp,
                                     assign_tol_deg=5.0)
                ok = bool(res.get("ok"))
                # index-slip gate: pitch must match the distance FK implies
                # FK proxy: the truth for this case (env.data is stale here - it
                # sits at whatever pose was rendered last).  Drifted by DIST_ERR so
                # the gate is shown to tolerate real FK error rather than an exact
                # prior it will never have on the rig.
                fk_d = truth * DIST_ERR
                ratio = G.pitch_ratio(res.get("pitch_px"), K, fk_d) if ok else None
                if ok and ratio is not None and not (0.7 <= ratio <= 1.4):
                    ok = False
                    res = dict(res, reason=f"index slip: pitch ratio {ratio:.2f}")
                err = None if not ok else round(float(res["plane_distance_mm"]) - truth, 2)
                if ok:
                    covered += 1
                    errors.append(abs(err))
                per_case.append((f"{sq}@{h:g}", None if not ok else err,
                                 res.get("reason")))
            mx = max(errors) if errors else None
            med = float(np.median(errors)) if errors else None
            rows.append({"lmin": lmin, "yaw_err_deg": yaw_err, "covered": covered,
                         "of": len(frames), "median": None if med is None else round(med, 2),
                         "max": mx, "per_case": per_case})
            print(f"  lmin {lmin:5.1f} yaw_err {yaw_err:4.1f} deg: {covered}/{len(frames)}  "
                  f"median {med if med is None else round(med,2)}  max {mx}", flush=True)

    print("\nworst-case detail at yaw_err 1.0 deg, lmin 18:")
    for rec in rows:
        if rec["lmin"] == 18.0 and rec["yaw_err_deg"] == 1.0:
            for name, err, reason in rec["per_case"]:
                print(f"  {name:>8}  {'—' if err is None else f'{err:+.2f} mm':>10}  {reason or ''}")

    (ROOT / "reports" / "task39_prior_probe.json").write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
