#!/usr/bin/env python3
"""Render the three review views at one fixed pose, for the #25 no-revert gate.

    python tools/rig_viewset.py --tag before --out reports/task25_view_before
    python tools/rig_viewset.py --tag after  --out reports/task25_view_after

Why this file deliberately does **not** import ``chess_sim.rig``: the gate is an
A/B on the routing change, so the measuring instrument must not change with the
thing it measures.  It reads the committed profile straight off disk (json +
hashlib) purely to stamp the run header.

The pose is solved once (IK, gripperframe site so the jaw tip lands on e4 at
60 mm above the playing surface) and written to ``reports/task25_pose.json``.
Every later run reuses those joints, so "before" and "after" are the same pose
to the last bit, not two IK solves that happen to agree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

POSE = ROOT / "reports" / "task25_pose.json"
SQUARE = "e4"
ABOVE_MM = 60.0


def stamp() -> dict:
    path = ROOT / "rig_profile" / "static.json"
    man = ROOT / "rig_profile" / "static.manifest.json"
    doc = json.loads(path.read_text())
    manifest = json.loads(man.read_text())
    blob = json.dumps(doc, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode()
    return {"profile_id": doc["name"], "revision": doc["revision"],
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "canonical_sha256": hashlib.sha256(blob).hexdigest(),
            "manifest_canonical_sha256": manifest["canonical_sha256"]}


def solve_pose(env) -> dict:
    board = env.board
    import chess
    sq = chess.parse_square(SQUARE)
    x, y = board.square_center(sq)
    # site +x is the approach axis and points down after the tilt task, so the
    # jaw tip sits jaw_tip_mm below the site origin on that axis.
    import mujoco
    drop = board.jaw_tip_mm / 1000.0
    want = np.array([x, y, board.top + ABOVE_MM / 1000.0])
    # site = tip - drop * approach; the approach axis is a soft tilt task, so
    # the site target is solved to a fixed point (4 passes is plenty: the axis
    # moves <1e-5 rad per pass at convergence).
    target = want + np.array([0.0, 0.0, drop])
    for _ in range(4):
        res = env.ik.solve(env.data, target)
        q = np.asarray(res.q, dtype=float)
        env.data.qpos[env.ik.qpos_adr] = q
        mujoco.mj_forward(env.model, env.data)
        mat = env.data.site_xmat[env.ik.site].reshape(3, 3)
        site = env.data.site_xpos[env.ik.site]
        target = want - mat[:, 0] * drop
    tip = site + mat[:, 0] * drop
    return {"square": SQUARE, "above_mm": ABOVE_MM,
            "joints_rad": [round(float(v), 12) for v in q],
            "ik_target_m": [round(float(v), 9) for v in target],
            "site_m": [round(float(v), 9) for v in site],
            "tip_m": [round(float(v), 9) for v in tip],
            "tip_above_board_mm": round(float((tip[2] - board.top) * 1000.0), 4),
            "tip_xy_vs_square_mm": [round(float((tip[0] - x) * 1000), 4),
                                    round(float((tip[1] - y) * 1000), 4)]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--size", default="640x480")
    ap.add_argument("--pose", default=str(POSE))
    args = ap.parse_args(argv)

    from PIL import Image
    from chess_sim.config import EnvConfig
    from chess_sim.env import ChessSimEnv

    width, height = (int(v) for v in args.size.split("x"))
    cfg = EnvConfig()
    if tuple(cfg.control.image_size) != (width, height):
        cfg = cfg.model_copy(update={"control": cfg.control.model_copy(
            update={"image_size": (width, height)})})
    env = ChessSimEnv(cfg)

    pose_path = Path(args.pose)
    if pose_path.exists():
        pose = json.loads(pose_path.read_text())
        q = np.asarray(pose["joints_rad"], float)
        env.data.qpos[env.ik.qpos_adr] = q
        import mujoco
        mujoco.mj_forward(env.model, env.data)
        reused = True
    else:
        pose = solve_pose(env)
        pose_path.parent.mkdir(parents=True, exist_ok=True)
        pose_path.write_text(json.dumps(pose, indent=2) + "\n")
        reused = False

    out = Path(args.out or (ROOT / "reports" / f"task25_view_{args.tag}"))
    out.mkdir(parents=True, exist_ok=True)

    frames = {
        "wrist": env.render("wrist"),
        "external": env.render("external"),
        "orbit": env.render(orbit=env.orbit_default()),
    }
    written = {}
    for name, frame in frames.items():
        path = out / f"{name}.png"
        Image.fromarray(frame).save(path)
        written[name] = {"path": str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path.resolve()),
                         "shape": list(frame.shape),
                         "bytes": path.stat().st_size,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    header = {"tag": args.tag, "size": [width, height], "pose_reused": reused,
              "pose": pose, "views": written, "rig": stamp()}
    print(json.dumps(header, indent=2, sort_keys=True))
    (out / "header.json").write_text(json.dumps(header, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
