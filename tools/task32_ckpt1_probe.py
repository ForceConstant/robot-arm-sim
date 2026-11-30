#!/usr/bin/env python3
"""Checkpoint 1 probe: what the rig actually resolves, using only pre-task code.

Deliberately imports **no** task-32 module (no rig_profile), so the numbers are
the ones the unchanged code paths produce for the environment it is run in:

    python tools/task32_ckpt1_probe.py --out reports/task32_ckpt1_service.json

Run it twice - once with the service environment (ROBOT_GRIPPER=cad_parallel,
ROBOT_GRIPPER_ASSETS=.private/gripper-assets-5y) and once with what the old
launcher produced (neither variable set, assets defaulted to the older mount).
The pair is the reference the resolver has to reproduce row by row.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(root: Path) -> str:
    lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}"
             for p in sorted(Path(root).rglob("*")) if p.is_file()]
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()


def probe() -> dict:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "live"))
    import numpy as np
    import mujoco
    import chess
    import chess_sim.gripper as GRIP
    import chess_sim.scene as SC
    import tip_frame
    from chess_sim.config import EnvConfig
    from chess_sim.env import ChessSimEnv
    from chess_sim.board_target import SQUARE_MM
    import chess as _chess

    cfg = json.loads((ROOT / "live" / "live_config.json").read_text())
    cal_path = ROOT / cfg.get("calibration", ".private/phase11d/calibration.json")
    cal = json.loads(cal_path.read_text())
    pack = Path(GRIP.ASSET_ROOT)

    fovy = float(SC.wrist_camera_fovy())
    out = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                            text=True).strip(),
        "env": {k: os.environ.get(k) for k in
                ("ROBOT_GRIPPER", "ROBOT_GRIPPER_ASSETS", "ROBOT_WRIST_CAMERA",
                 "ROBOT_WRIST_FOVY")},
        "tool.gripper": GRIP.KIND,
        "tool.asset_pack": str(pack),
        "tool.pack_sha256": sha256_tree(pack) if pack.is_dir() else None,
        "tool.pack_profile_sha256": (sha256_file(pack / "profile.json")
                                     if (pack / "profile.json").exists() else None),
        "tool.pack_source_microversion": (
            json.loads((pack / "profile.json").read_text()).get("source_microversion")
            if (pack / "profile.json").exists() else None),
        "tool.tip_in_chain_m": round(float(-tip_frame.TIP_IN_CHAIN[2, 3]), 9),
        "capture.camera_source": SC.CAMERA_SOURCE,
        "capture.fovy_deg": round(fovy, 4),
        "capture.focal_px": round(240.0 / math.tan(math.radians(fovy) / 2.0), 4),
        "capture.bench_calibration.intrinsics_px": cal.get("intrinsics"),
        "capture.bench_calibration.distortion": cal.get("distortion"),
        "capture.camera_in_tool": cal.get("camera_in_tool"),
        "board.square_mm": float(SQUARE_MM),
        "board.grid": [int(round(len(_chess.SQUARES) ** 0.5))] * 2,
        "motion.take_up_deg": cfg.get("backlash_take_up_deg"),
        "motion.settle_s": cfg.get("settle_s"),
        "motion.move_tolerance_mm": cfg.get("move_tolerance_mm"),
        "motion.speed_scale": cfg.get("speed_scale"),
    }
    import re
    gains = {f"position_{k}": int(v) for k, v in
             re.findall(r"position_([pid])_coefficient\s*=\s*(-?\d+)",
                        (ROOT / "live" / "pi_bridge" / "app.py").read_text())}
    out.update({f"motion.{k}": v for k, v in gains.items()})

    # Mount geometry, exactly as tools/stage3_1dof_height.reference_constants does.
    cam_in_tool = np.asarray(cal["camera_in_tool"], float)
    env = ChessSimEnv(EnvConfig())
    try:
        env.reset(chess.STARTING_FEN)
        site = env.ik.site
        cam = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        R_tip = env.data.site_xmat[site].reshape(3, 3)
        tip_world = env.data.site_xpos[site].copy()
        delta = R_tip.T @ (env.data.cam_xpos[cam] - tip_world) - cam_in_tool[:3, 3]
        out["tool.mount_gap_mm"] = round(float(np.linalg.norm(delta)) * 1000.0, 3)
        out["tool.parked_tip_mm"] = round(float((tip_world[2] - env.board.top) * 1000.0), 3)
        out["capture.render_size"] = [int(env.model.vis.global_.offwidth),
                                      int(env.model.vis.global_.offheight)]
    finally:
        env.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()
    doc = probe()
    doc["label"] = args.label
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(f"wrote {path}")
    for key in ("tool.gripper", "tool.asset_pack", "capture.fovy_deg", "capture.focal_px",
                "tool.mount_gap_mm", "tool.parked_tip_mm", "tool.tip_in_chain_m"):
        print(f"  {key}: {doc[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
