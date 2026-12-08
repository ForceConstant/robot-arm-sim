#!/usr/bin/env python3
"""#38: is the c3 height-sweep branch flip sim-only?

Same twelve board targets (c3 centre, tip 120 -> 10 mm, 10 mm steps), three
solver paths, two seed policies:

  sim    chess_sim.ik.So101Ik over the review-film scene (the #35 harness path)
  live   MoveSolver -> ArmKinematics (scipy least_squares, the live default)
  mink   MoveSolver -> MinkArm (So101Ik over the chain-derived model)

Seed policies, identical for every solver:

  home   reset to the configured home pose before every step - what
         tools/task35_aim_rerun.py does through ReviewRenderer.pose
  warm   seed step k from the step k-1 solution, i.e. what a real descent
         would hand the solver

For the live-side solvers the "console" column is additionally reported: the
exact /move xyz call (solve_tip with the chain->tip transform), whose seed list
is shared by both solvers by construction.

No HTTP, no bridge, no hardware.  Simulation and CPU maths only.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live"))
sys.path.insert(0, str(ROOT / "tools"))

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("ROBOT_GRIPPER", "cad_parallel")
os.environ.setdefault("ROBOT_GRIPPER_ASSETS",
                      str(ROOT / ".private" / "gripper-assets-5y"))

import mujoco  # noqa: E402

import review_film as rf  # noqa: E402

SQUARE = "c3"
HEIGHTS = [120, 110, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
          "wrist_roll", "gripper")


def sign_pattern(lift: float, elbow: float) -> str:
    return ("+" if lift >= 0.0 else "-") + ("+" if elbow >= 0.0 else "-")


def max_delta(prev: list[float] | None, now: list[float]) -> float | None:
    if prev is None:
        return None
    return float(max(abs(a - b) for a, b in zip(prev[:5], now[:5])))


# ---------------------------------------------------------------- sim solver
def sim_rows(env, home_q: np.ndarray, targets: list[tuple[int, np.ndarray]]):
    """So101Ik on the review-film scene.  `home_q` is qpos order (radians)."""
    site = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE,
                             "so101:gripperframe")
    out = {}
    for policy in ("home", "warm"):
        rows, prev = [], None
        for tip_mm, target in targets:
            seed = home_q.copy() if policy == "home" or prev is None else np.concatenate(
                [np.radians(prev[:5]), home_q[5:]])
            env.data.qpos[env._joint_qpos] = seed
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            res = env.ik.solve(env.data, target)
            q = np.asarray(res.q, dtype=float)
            joints = [float(np.degrees(v)) for v in q] + [float(home_q[5] * 180 / math.pi)]
            env.data.qpos[env._joint_qpos] = np.concatenate([q, home_q[5:]])
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            tip = np.asarray(env.data.site_xpos[site], dtype=float)
            row = {
                "tip_mm": tip_mm,
                "joints_deg": [round(v, 3) for v in joints],
                "lift": round(joints[1], 3),
                "elbow": round(joints[2], 3),
                "wrist_flex": round(joints[3], 3),
                "roll": round(joints[4], 3),
                "pan": round(joints[0], 3),
                "branch": sign_pattern(joints[1], joints[2]),
                "ik_error_mm": round(float(np.linalg.norm(tip - target)) * 1000.0, 3),
                "tilt_deg": round(float(np.degrees(res.tilt)), 3),
                "step_delta_deg": (None if prev is None else
                                   round(max_delta(prev, joints), 3)),
            }
            prev = joints
            rows.append(row)
        out[policy] = rows
    return out


# --------------------------------------------------------------- live solvers
def live_board_frame():
    from kinematics import frame_at

    raw = json.loads((ROOT / "live" / "board.json").read_text())
    normal = raw.get("normal")
    return frame_at(float(raw["x_mm"]), float(raw["y_mm"]), float(raw["z_mm"]),
                    float(raw["yaw_deg"]), normal=normal)


def build_live():
    from chess_sim.wrist_calibration import WristCalibration
    from kinematics import ArmKinematics
    from mink_arm import MinkArm
    from solver import MoveSolver
    from tip_frame import TIP_IN_CHAIN

    cal = WristCalibration.load(str(ROOT / ".private" / "phase11d" / "calibration.json"))
    board = live_board_frame()
    # One limit set for both solvers: the chain's own.  Passing limits into
    # MinkArm is what the live app does after the bridge refresh; here we use
    # the calibrated chain's limits so least_squares and mink see identical
    # ranges and "which solver" is not confounded with "which limits".
    probe = MinkArm(cal, TIP_IN_CHAIN, limits=None)
    limits = {name: tuple(v) for name, v in probe.info["limits_deg"].items()}
    kin = ArmKinematics(cal, limits, board, pan_offset_deg=-4.1)
    ls = MoveSolver(kin, calibration=cal, tip_in_chain=TIP_IN_CHAIN, use_mink=False)
    mk = MoveSolver(kin, calibration=cal, tip_in_chain=TIP_IN_CHAIN, use_mink=True,
                    mink=probe)
    return kin, ls, mk, TIP_IN_CHAIN, probe.info


def live_rows(kin, solver, tip_in_chain, square_xy, home_deg, policy: str):
    from scipy.spatial.transform import Rotation

    rows, prev = [], None
    x_mm, y_mm = square_xy(SQUARE)
    inverse_tip = np.linalg.inv(np.asarray(tip_in_chain, dtype=float))
    for tip_mm in HEIGHTS:
        seed = list(home_deg) if policy == "home" or prev is None else list(prev)
        tip_goal = kin.xyz_target(x_mm, y_mm, float(tip_mm), 0.0)
        chain_goal = tip_goal @ inverse_tip
        res = solver.solve(chain_goal, seed)
        joints = [float(res["joints_deg"][n]) for n in JOINTS]
        row = {
            "tip_mm": tip_mm,
            "joints_deg": [round(v, 3) for v in joints],
            "lift": round(joints[1], 3),
            "elbow": round(joints[2], 3),
            "wrist_flex": round(joints[3], 3),
            "roll": round(joints[4], 3),
            "pan": round(joints[0], 3),
            "branch": sign_pattern(joints[1], joints[2]),
            "ik_error_mm": res["position_error_mm"],
            "approach_error_deg": res["approach_error_deg"],
            "starts": res.get("starts"),
            "step_delta_deg": (None if prev is None else
                               round(max_delta(prev, joints), 3)),
        }
        prev = joints
        rows.append(row)
    return rows


def console_rows(kin, solver, tip_in_chain, square_xy, home_deg, policy: str):
    """The actual /move xyz call: solve_tip(point, seed, jaw_frame, span)."""
    rows, prev = [], None
    x_mm, y_mm = square_xy(SQUARE)
    for tip_mm in HEIGHTS:
        seed = list(home_deg) if policy == "home" or prev is None else list(prev)
        point = kin.board_point(x_mm, y_mm, float(tip_mm))
        res, _goal = solver.solve_tip(point, seed, tip_in_chain, 0.0)
        joints = [float(res["joints_deg"][n]) for n in JOINTS]
        rows.append({
            "tip_mm": tip_mm,
            "joints_deg": [round(v, 3) for v in joints],
            "lift": round(joints[1], 3),
            "elbow": round(joints[2], 3),
            "wrist_flex": round(joints[3], 3),
            "roll": round(joints[4], 3),
            "pan": round(joints[0], 3),
            "branch": sign_pattern(joints[1], joints[2]),
            "ik_error_mm": res["position_error_mm"],
            "approach_error_deg": res["approach_error_deg"],
            "starts": res.get("starts"),
            "step_delta_deg": (None if prev is None else
                               round(max_delta(prev, joints), 3)),
        })
        prev = joints
    return rows


def main() -> int:
    from kinematics import square_xy

    out = {"square": SQUARE, "heights_mm": HEIGHTS, "solvers": {}}

    # ---- sim
    r = rf.ReviewRenderer()
    env = r.scene("reference")
    home = rf._home_pose_sim(env)
    targets = []
    for h in HEIGHTS:
        x, y = env.board.square_center(SQUARE)
        targets.append((h, np.array([x, y, env.board.top + h / 1000.0])))
    out["sim_board"] = {
        "origin_mm": [round(float(v) * 1000, 3) for v in env.board.origin],
        "yaw_deg": round(math.degrees(env.board.yaw), 3),
        "top_mm": round(float(env.board.top) * 1000, 3),
    }
    out["sim_home_deg"] = [round(float(np.degrees(v)), 3) for v in home]
    sim = sim_rows(env, home, targets)
    out["solvers"]["sim_So101Ik"] = sim
    print("sim done")

    # ---- live
    kin, ls, mk, tip_in_chain, minfo = build_live()
    out["live_board"] = kin.board_mm()
    out["live_limits_deg"] = {k: [round(v, 3) for v in val]
                              for k, val in kin.limits.items()}
    cfg = json.loads((ROOT / "live" / "live_config.json").read_text())
    home_deg = [float(cfg["home_joints"][n]) for n in JOINTS]
    out["live_home_deg"] = home_deg
    out["mink_info"] = {k: v for k, v in minfo.items()
                        if k in ("limits_deg", "tip_in_chain_m", "tool_boxes")}

    for name, solver in (("live_least_squares", ls), ("live_mink", mk)):
        out["solvers"][name] = {}
        for policy in ("home", "warm"):
            out["solvers"][name][policy] = live_rows(
                kin, solver, tip_in_chain, square_xy, home_deg, policy)
            out["solvers"][name]["console_" + policy] = console_rows(
                kin, solver, tip_in_chain, square_xy, home_deg, policy)
            print(name, policy, "done")

    path = ROOT / "reports" / "task38_solver_compare.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
