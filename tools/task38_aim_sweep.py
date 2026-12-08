#!/usr/bin/env python3
"""#38: c3 height sweep with and without warm-start seeding.

Same 12 targets, same camera, same board and the same aim measurement as
``tools/task35_aim_rerun.py``.  The only difference is the IK seed:

  home  every step is solved from the home pose, exactly as
        ``ReviewRenderer.pose`` does (the baseline / #35 harness path);
  warm  step k is solved from the step k-1 joint solution, which is what a
        continuous descent hands a solver.

Measured per step: the five arm joints, step-to-step joint delta, IK error,
tilt, the aim pixel and whether it lands inside the target square.

    MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python tools/task38_aim_sweep.py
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

import review_film as rf  # noqa: E402
import task35_aim_rerun as t35  # noqa: E402

HEIGHTS = [120, 110, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10]
SQUARE = "c3"


def sweep(env, warm: bool) -> list[dict]:
    cid, fovy, K = t35.camera_model(env)
    home = rf._home_pose_sim(env)
    rows: list[dict] = []
    prev = None
    for tip_mm in HEIGHTS:
        start = (home if (not warm or prev is None) else np.asarray(prev, float))
        env.data.qpos[env._joint_qpos] = start
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)

        x, y = env.board.square_center(SQUARE)
        target = np.array([x, y, env.board.top + tip_mm / 1000.0], dtype=float)
        solved = env.ik.solve(env.data, target)
        joints = np.asarray(start, float).copy()
        joints[:5] = solved.q
        env.data.qpos[env._joint_qpos] = joints
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)

        quad = t35.square_quad(env, SQUARE)
        quad_px = np.array([t35.project(env, cid, K, p) for p in quad])
        centre_w = env.board.square_center(SQUARE)
        centre_px = t35.project(env, cid, K, [centre_w[0], centre_w[1], env.board.top])
        aim_p, _origin, _tip = t35.aim_world(env)
        aim_px = t35.project(env, cid, K, aim_p) if aim_p is not None else None
        ok = bool(aim_px is not None and all(q is not None for q in quad_px)
                  and t35.inside(quad_px, aim_px))
        d_centre = (float(np.linalg.norm(aim_px - centre_px))
                    if aim_px is not None and centre_px is not None else float("nan"))
        d_mm = (float(np.linalg.norm(aim_p[:2] - np.asarray(centre_w))) * 1000.0
                if aim_p is not None else float("nan"))

        qdeg = [float(v) * 180.0 / math.pi for v in solved.q]
        prev_deg = None if prev is None else [float(v) * 180.0 / math.pi for v in prev[:5]]
        delta = (None if prev_deg is None else
                 round(max(abs(a - b) for a, b in zip(prev_deg, qdeg)), 3))
        rows.append({
            "tip_mm": tip_mm,
            "pan_deg": round(qdeg[0], 3),
            "lift_deg": round(qdeg[1], 3),
            "elbow_deg": round(qdeg[2], 3),
            "wrist_flex_deg": round(qdeg[3], 3),
            "roll_deg": round(qdeg[4], 3),
            "step_delta_deg": delta,
            "ik_error_mm": round(float(solved.position_error) * 1000.0, 3),
            "tilt_deg": round(float(np.degrees(solved.tilt)), 3),
            "in_square": ok,
            "aim_px": None if aim_px is None else [round(float(v), 2) for v in aim_px],
            "aim_to_centre_px": (None if math.isnan(d_centre) else round(d_centre, 2)),
            "aim_to_centre_mm": (None if math.isnan(d_mm) else round(d_mm, 2)),
        })
        prev = joints
    return rows


def summary(rows: list[dict]) -> dict:
    ins = sum(1 for r in rows if r["in_square"])
    deltas = [r["step_delta_deg"] for r in rows if r["step_delta_deg"] is not None]
    tilts = [r["tilt_deg"] for r in rows]
    tilt_steps = [abs(b - a) for a, b in zip(tilts, tilts[1:])]
    return {
        "in_square": f"{ins}/{len(rows)}",
        "max_step_delta_deg": round(max(deltas), 3) if deltas else None,
        "max_tilt_step_deg": round(max(tilt_steps), 3) if tilt_steps else None,
        "tilt_monotonic": all(b <= a + 1e-9 for a, b in zip(tilts, tilts[1:])),
        "max_ik_error_mm": round(max(r["ik_error_mm"] for r in rows), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/task38_aim_sweep.json")
    args = ap.parse_args()
    r = rf.ReviewRenderer()
    env = r.scene("reference")
    cid, fovy, K = t35.camera_model(env)
    result = {
        "square": SQUARE, "heights_mm": HEIGHTS, "camera": "wrist_landscape",
        "fovy_deg": fovy,
        "board": {"origin_mm": [round(float(v) * 1000, 3) for v in env.board.origin],
                  "yaw_deg": round(math.degrees(env.board.yaw), 3),
                  "top_mm": round(float(env.board.top) * 1000, 3)},
        "policies": {},
    }
    for name, warm in (("home", False), ("warm", True)):
        rows = sweep(env, warm)
        result["policies"][name] = {"rows": rows, "summary": summary(rows)}
        print(name, result["policies"][name]["summary"])
        for row in rows:
            print("  {tip_mm:>3}  in={in_square!s:5}  d={step_delta_deg}  tilt={tilt_deg}"
                  "  err={ik_error_mm}  aim={aim_to_centre_px}".format(**row))
    path = ROOT / args.out
    path.write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
