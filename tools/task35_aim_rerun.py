#!/usr/bin/env python3
"""#35 re-run: aim continuity on the 2026-11-30 capture path.

The first #35 run measured a 25-34 mm physical aim error and lost the target
below 30 mm, on a view that turned out to be rotated ~90 deg by an unconverted
park-pose roll, framed by the perception camera at fovy 47.0, over a board
seeded 17.74 mm from the real one.

This run uses the single capture path (tools/review_film.py): camera
`wrist_landscape`, fovy `WRIST_COMPARISON_FOVY_DEG`, board from
`live/board.json`, pose by IK from the converted home pose.  Aim, overlay,
target square and the render all read the same compiled camera and the same
board, so the overlay cannot be drawn from a different camera than the frame.

Measured per step: the aim ray (jaw origin -> jaw tip, extended to the board
plane) projected into the image, the target square centre and its four corners
projected the same way, and whether the aim pixel lands inside the square.

    ROBOT_GRIPPER=cad_parallel ROBOT_GRIPPER_ASSETS=.private/gripper-assets-5y \\
    PYTHONPATH=. .venv/bin/python tools/task35_aim_rerun.py --square c3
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

TIP_IN_GRIPPER = np.array([0.0, 0.0, -0.1106])
HEIGHTS = [120, 110, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10]


def camera_model(env, name="wrist_landscape"):
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if cid < 0:
        raise SystemExit(f"no camera {name!r} in the compiled model")
    fovy = float(env.model.cam_fovy[cid])
    fy = 240.0 / math.tan(math.radians(fovy) / 2.0)
    return cid, fovy, np.array([[fy, 0.0, 320.0], [0.0, fy, 240.0], [0.0, 0.0, 1.0]])


def project(env, cid, K, p_world):
    R = env.data.cam_xmat[cid].reshape(3, 3)
    t = env.data.cam_xpos[cid]
    c = R.T @ (np.asarray(p_world, float) - t)
    z = -c[2]
    if z <= 1e-9:
        return None
    u = K[0, 2] + K[0, 0] * c[0] / z
    v = K[1, 2] - K[1, 1] * c[1] / z
    return np.array([u, v])


def square_quad(env, square):
    x, y = env.board.square_center(square)
    half = env.board.square / 2.0
    top = env.board.top
    return np.array([[x - half, y - half, top], [x + half, y - half, top],
                     [x + half, y + half, top], [x - half, y + half, top]])


def aim_world(env):
    """Jaw origin -> jaw tip, extended to the board plane."""
    bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "so101:gripper")
    origin = np.asarray(env.data.xpos[bid], float)
    R = np.asarray(env.data.xmat[bid], float).reshape(3, 3)
    tip = origin + R @ TIP_IN_GRIPPER
    direction = tip - origin
    n = direction / np.linalg.norm(direction)
    if abs(n[2]) < 1e-6:
        return None, origin, tip
    s = (env.board.top - tip[2]) / n[2]
    return tip + s * n, origin, tip


def inside(poly, pt):
    return cv2.pointPolygonTest(poly.reshape(-1, 1, 2).astype(np.float32),
                                (float(pt[0]), float(pt[1])), False) >= 0


def draw(frame, env, cid, K, quad_px, aim_px, tip_px, headline, subline):
    img = frame.copy()
    for k in range(8):                                   # board grid
        a = env.board.square_center(chess_name(k, 0))
        b = env.board.square_center(chess_name(k, 7))
        p0 = project(env, cid, K, [a[0], a[1], env.board.top])
        p1 = project(env, cid, K, [b[0], b[1], env.board.top])
        if p0 is not None and p1 is not None:
            cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), (70, 70, 70), 1)
    for k in range(8):
        a = env.board.square_center(chess_name(0, k))
        b = env.board.square_center(chess_name(7, k))
        p0 = project(env, cid, K, [a[0], a[1], env.board.top])
        p1 = project(env, cid, K, [b[0], b[1], env.board.top])
        if p0 is not None and p1 is not None:
            cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), (70, 70, 70), 1)
    if quad_px is not None:
        cv2.polylines(img, [quad_px.astype(np.int32)], True, (0, 255, 0), 2)
    if aim_px is not None:
        a = tuple(aim_px.astype(int))
        cv2.drawMarker(img, a, (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
    if tip_px is not None:
        cv2.circle(img, tuple(tip_px.astype(int)), 4, (255, 0, 255), -1)
    cv2.rectangle(img, (0, 0), (img.shape[1], 46), (0, 0, 0), -1)
    cv2.putText(img, headline, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, subline, (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def chess_name(f, r):
    return "abcdefgh"[f] + "12345678"[r]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--square", default="c3")
    ap.add_argument("--out", default="reports/task35_rerun")
    ap.add_argument("--warm-start", action="store_true",
                    help="seed each step from the previous solution instead of "
                         "the home pose (task #38: keeps the IK branch continuous)")
    args = ap.parse_args()
    out = ROOT / args.out
    (out / "wrist").mkdir(parents=True, exist_ok=True)
    (out / "third").mkdir(parents=True, exist_ok=True)

    r = rf.ReviewRenderer()
    env = r.scene("reference")
    cid, fovy, K = camera_model(env)
    print(f"camera wrist_landscape  fovy {fovy:.4f}  fy {K[1,1]:.2f}")
    print(f"board {np.round(env.board.origin,4)} yaw {math.degrees(env.board.yaw):.2f}  square {args.square}")

    rows = []
    prev_qpos = None
    for tip_mm in HEIGHTS:
        info = r.pose(args.square, float(tip_mm),
                      seed_qpos=prev_qpos if args.warm_start else None)
        if args.warm_start:
            prev_qpos = np.asarray(info["qpos"], dtype=float)
        quad = square_quad(env, args.square)
        quad_px = np.array([project(env, cid, K, p) for p in quad])
        centre_w = env.board.square_center(args.square)
        centre_px = project(env, cid, K, [centre_w[0], centre_w[1], env.board.top])
        aim_p, origin, tip_p = aim_world(env)
        aim_px = project(env, cid, K, aim_p) if aim_p is not None else None
        tip_px = project(env, cid, K, tip_p)

        ok = bool(aim_px is not None and quad_px is not None and
                  all(q is not None for q in quad_px) and inside(quad_px, aim_px))
        d_centre = (float(np.linalg.norm(aim_px - centre_px))
                    if aim_px is not None and centre_px is not None else float("nan"))
        d_mm = (float(np.linalg.norm(aim_p[:2] - np.asarray(centre_w))) * 1000.0
                if aim_p is not None else float("nan"))

        head = f"{args.square}  tip {tip_mm} mm   aim in square: {'YES' if ok else 'NO'}"
        sub = (f"aim px ({aim_px[0]:.0f},{aim_px[1]:.0f})  centre px "
               f"({centre_px[0]:.0f},{centre_px[1]:.0f})  {d_centre:.1f} px   "
               f"aim on board {d_mm:.1f} mm from centre" if aim_px is not None else "aim: off plane")
        wrist_raw = np.ascontiguousarray(env.render(camera="wrist_landscape"))
        third_raw = np.ascontiguousarray(env.render(camera="external"))
        cv2.imwrite(str(out / "wrist" / f"w{HEIGHTS.index(tip_mm):02d}_{tip_mm:03d}.png"),
                    cv2.cvtColor(draw(wrist_raw, env, cid, K, quad_px, aim_px, tip_px, head, sub),
                                 cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / "third" / f"t{HEIGHTS.index(tip_mm):02d}_{tip_mm:03d}.png"),
                    cv2.cvtColor(draw(third_raw, env, cid, K, None, None, None,
                                      f"third person  {args.square} tip {tip_mm} mm", ""),
                                 cv2.COLOR_RGB2BGR))
        rows.append({"tip_mm": tip_mm, "in_square": ok, "aim_px": None if aim_px is None else aim_px.tolist(),
                     "centre_px": None if centre_px is None else centre_px.tolist(),
                     "aim_to_centre_px": None if math.isnan(d_centre) else round(d_centre, 2),
                     "aim_to_centre_mm": None if math.isnan(d_mm) else round(d_mm, 2),
                     "ik_error_mm": info["ik_error_mm"], "tilt_deg": info["tilt_deg"]})
        print(f"  tip {tip_mm:3d}  in_square={ok!s:5}  aim {d_centre:6.1f} px  "
              f"{d_mm:6.1f} mm   ik {info['ik_error_mm']:.3f}")

    ins = sum(1 for x in rows if x["in_square"])
    med = float(np.median([x["aim_to_centre_px"] for x in rows if x["aim_to_centre_px"] is not None]))
    report = {"square": args.square, "camera": "wrist_landscape", "fovy_deg": fovy,
              "board": {"origin_mm": (list(np.asarray(env.board.origin) * 1000)),
                        "yaw_deg": math.degrees(env.board.yaw)},
              "steps": rows, "in_square": f"{ins}/{len(rows)}",
              "median_aim_to_centre_px": round(med, 2)}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nin square: {ins}/{len(rows)}   median aim->centre {med:.1f} px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
