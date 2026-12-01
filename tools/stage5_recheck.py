#!/usr/bin/env python3
"""#24 re-run: Stage 5's descent experiment on the 2026-11-30 capture path.

The original run rendered `env.render(camera=Camera.WRIST)` with f = 552 px (the
perception lens, fovy 47.0), so its A1/A2/B5 verdicts were obtained on a view that
is rotated ~90 deg from the rig and magnified differently.

This re-runs the same experiment - same squares, same ladder, same targets, same
closed-loop decision logic (stage5_descent_tracking_common: geometric_ladder,
stop_rule, next_command_z), same metrology (stage5_metrology.measure_grid5 with
pitch_policy stage4_first), same gates - on the capture path:
`wrist_landscape`, fovy 35.6995 (f 745.29), board from live/board.json.

The mount offset (camera height above the tip) is a rigid constant.  It is
measured from the simulator each step and reported, never assumed, and it is the
same correction the original applied as "the Stage-3 mount correction".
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
import stage5_descent_tracking_common as D
from stage5_metrology import measure_grid5

SQUARES = [("h8", 10.6, "r"), ("g8", 18.5, "n"), ("a1", 10.6, "r"),
           ("b2", 22.4, "p"), ("d4", 16.0, "empty"), ("e4", 16.0, "empty")]
TIP_TOP_MM = 113.3
N_STEPS = 14
MAX_STEP_MM = 6.0
MAX_DESCENT_STEPS = 40
GATES = {"A2_p95_mm": 2.0, "A2_max_mm": 4.0, "A3_final_mm": 3.0,
         "B5_within_1p5_of_6": 5, "B5_worst_mm": 3.0, "B6_below_target_mm": 2.0}
LENS_DIST = np.asarray([-0.102251, 0.685733, 0.001112, 0.003239, 0.0]).reshape(-1, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "stage5_recheck_20261130.json"))
    ap.add_argument("--phase", choices=("A", "B", "both"), default="both")
    args = ap.parse_args()

    r = rf.ReviewRenderer()
    env = r.scene("reference")
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_landscape")
    fovy = float(env.model.cam_fovy[cid])
    fy = 240.0 / math.tan(math.radians(fovy) / 2.0)
    K = np.array([[fy, 0.0, 320.0], [0.0, fy, 240.0], [0.0, 0.0, 1.0]])
    print(f"camera wrist_landscape fovy {fovy:.4f} f {fy:.2f}  board "
          f"{np.round(env.board.origin,4)} yaw {math.degrees(env.board.yaw):.1f}")

    def measure(square, z_cmd, pass_name):
        info = r.pose(square, float(z_cmd))
        rgb = np.ascontiguousarray(r.frame(square, float(z_cmd)))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        truth_cam = (float(env.data.cam_xpos[cid][2]) - float(env.board.top)) * 1000.0
        truth_tip = (float(env.data.site_xpos[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "so101:gripperframe")][2])
            - float(env.board.top)) * 1000.0
        det = gray if pass_name == "clean" else G.undistort_image(
            G.distort_image(gray, K, LENS_DIST), K, LENS_DIST)
        res = measure_grid5(det, K, pitch_policy="stage4_first")
        ok = bool(res.get("ok"))
        est_cam = float(res["plane_distance_mm"]) if ok else None
        offset = truth_cam - truth_tip
        est_tip = None if est_cam is None else est_cam - offset
        return {"square": square, "pass": pass_name, "cmd_tip_mm": round(float(z_cmd), 3),
                "ik_error_mm": round(float(info["ik_error_mm"]), 3),
                "truth_tip_mm": round(truth_tip, 3), "truth_cam_mm": round(truth_cam, 3),
                "mount_offset_mm": round(offset, 3),
                "ok": ok, "est_tip_mm": None if est_tip is None else round(est_tip, 3),
                "err_mm": None if est_tip is None else round(est_tip - truth_tip, 3),
                "pitch_px": (round(float(res["pitch_px"]), 4) if ok and res.get("pitch_px") else None),
                "reason": res.get("reason")}

    rows, phaseB = [], []
    for square, target, piece in SQUARES:
        ladder = D.geometric_ladder(TIP_TOP_MM, target, N_STEPS)
        print(f"\n{square} ({piece}) target {target} mm, ladder {len(ladder)} steps")
        if args.phase == "B":
            got = []
        else:
            got = []
        for name in ("clean", "distorted") if args.phase != "B" else ():
            for i, z in enumerate(ladder):
                rec = measure(square, z, name)
                rec.update(step=i, n_steps=len(ladder), ladder="phaseA")
                rows.append(rec)
            got = [x for x in rows if x["square"] == square and x["pass"] == name]
            st = D.stats([x["err_mm"] for x in got if x["err_mm"] is not None])
            print(f"  {name:10s} {st['n']}/{len(got)}  p50 {st['p50']}  p95 {st['p95']}  max {st['max']}")

        # Phase B: closed loop on the estimate
        z = TIP_TOP_MM
        prev_est = prev_cmd = None
        misses = 0
        for step in range(MAX_DESCENT_STEPS):
            rec = measure(square, z, "clean")
            rec.update(step=step, ladder="phaseB")
            rows.append(rec)
            dec = D.stop_rule(rec["est_tip_mm"], target, prev_est_mm=prev_est,
                              prev_cmd_mm=prev_cmd, cmd_mm=z, misses=misses)
            if dec.retry:
                misses += 1
                continue
            misses = 0
            if dec.action != "continue":
                phaseB.append({"square": square, "target_mm": target,
                               "landing_truth_mm": rec["truth_tip_mm"],
                               "landing_est_mm": rec["est_tip_mm"],
                               "landing_err_mm": round(rec["truth_tip_mm"] - target, 3),
                               "stop_reason": dec.reason, "steps": step + 1})
                print(f"  phaseB {dec.action:6s} after {step+1} steps: truth "
                      f"{rec['truth_tip_mm']} target {target} -> {dec.reason}")
                break
            prev_est, prev_cmd = rec["est_tip_mm"], z
            z = D.next_command_z(z, target, MAX_STEP_MM)
        else:
            phaseB.append({"square": square, "target_mm": target,
                           "landing_truth_mm": rec["truth_tip_mm"],
                           "landing_est_mm": rec["est_tip_mm"],
                           "landing_err_mm": round(rec["truth_tip_mm"] - target, 3),
                           "stop_reason": "exhausted_max_descent_steps",
                           "steps": MAX_DESCENT_STEPS})
            print(f"  phaseB EXHAUSTED after {MAX_DESCENT_STEPS} steps: truth "
                  f"{rec['truth_tm'] if False else rec['truth_tip_mm']} target {target}")

    # ---- gates
    okA = [x for x in rows if x.get("ladder") == "phaseA"]
    missing = [f"{x['square']}/{x['pass']}/step{x['step']}" for x in okA if not x["ok"]]
    errs = [abs(x["err_mm"]) for x in okA if x["err_mm"] is not None]
    st = D.stats(errs)
    a2 = st["n"] > 0 and st["p95"] <= GATES["A2_p95_mm"] and st["max"] <= GATES["A2_max_mm"]
    final = {}
    for square, target, _ in SQUARES:
        for name in ("clean", "distorted"):
            sel = [x for x in okA if x["square"] == square and x["pass"] == name]
            if sel:
                final[f"{square}/{name}"] = abs(sel[-1]["err_mm"]) if sel[-1]["err_mm"] is not None else None
    a3 = all(v is not None and v <= GATES["A3_final_mm"] for v in final.values())
    within = [abs(b["landing_err_mm"]) for b in phaseB if abs(b["landing_err_mm"]) <= 1.5]
    worst = max((abs(b["landing_err_mm"]) for b in phaseB), default=None)
    b5 = len(within) >= GATES["B5_within_1p5_of_6"] and (worst is not None and worst <= GATES["B5_worst_mm"])
    below = max((-(b["landing_err_mm"]) for b in phaseB), default=0.0)

    verdict = {
        "A1_coverage": {"missing": missing, "estimated": st["n"], "of": len(okA),
                        "gate": "PASS" if not missing else "FAIL"},
        "A2_accuracy": {"p50": st["p50"], "p95": st["p95"], "max": st["max"],
                        "gate": "PASS" if a2 else "FAIL"},
        "A3_grasp_band": {"final_by_square_pass": final, "gate": "PASS" if a3 else "FAIL"},
        "B5_landing": {"within_1p5": len(within), "of": len(phaseB), "worst_mm": worst,
                       "gate": "PASS" if b5 else "FAIL"},
        "B6_no_under_drive": {"max_below_target_mm": round(float(below), 3),
                              "gate": "PASS" if below <= GATES["B6_below_target_mm"] else "FAIL"},
    }
    print("\n=== gates ===")
    for k, v in verdict.items():
        print(f"  {k:20s} {v['gate']:4s}  {json.dumps({a: b for a, b in v.items() if a != 'gate'})[:150]}")
    Path(args.out).write_text(json.dumps({"camera": "wrist_landscape", "fovy_deg": fovy,
                                          "gates": GATES, "rows": rows,
                                          "phaseB": phaseB, "verdict": verdict}, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
